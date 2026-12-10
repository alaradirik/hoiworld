"""
Foreground-biased self-attention for Wan2.2-Fun-A14B-Control via FlexAttention.

This module is fully self-contained: it does not edit any existing model or
pipeline code. It monkeypatches the self-attention forward of the DiT blocks
(mirroring the existing `enable_usp()` pattern) and swaps the pipeline's
`model_fn` for a thin wrapper that installs a per-block attention-bias context.

Bias (added in logit space, per self-attention op):

    score(q, k) += gate[layer, head] * tgate(t) * fg[k] * (bg[q] if bg_to_fg else 1)

where
    fg[k] in {0, 1}   : key token belongs to the foreground (hands / objects).
    bg[q] in {0, 1}   : query token is background (video token and not foreground).
    tgate(t)          : timestep gate, larger at high noise.
    gate[layer, head] : learnable, zero-initialized per-(layer, head) scalar.

With `gate == 0` the path is numerically identical to the base model.
"""

import types

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from einops import rearrange
from torch.nn.attention.flex_attention import flex_attention

from .wan_video_dit import rope_apply


# The flex-attention callable (compiled or eager). Selected in enable_biased_attn.
_FLEX_FN = flex_attention


def pool_fg_mask_to_tokens(fg_mask, num_frames, height, width, patch=(1, 2, 2), vae_spatial=8, vae_temporal=4):
    """Pool a pixel-space foreground mask [T, H, W] (values in {0, 1}) to the DiT
    token grid, flattened in `(f h w)` order to match the patchified latents.

    Spatial pooling uses adaptive max-pool to `(height // 16, width // 16)`
    (VAE 8x downsample * patch 2x). Temporal pooling follows the VAE causal
    grouping: latent frame 0 <- pixel frame 0; latent frame i>=1 <- max over
    pixel frames [4i-3 .. 4i].
    """
    m = torch.as_tensor(np.asarray(fg_mask)).float()
    if m.dim() == 4:
        # Squeeze a trailing/leading channel dim if present.
        if m.shape[-1] in (1, 3):
            m = m[..., 0]
        else:
            m = m.squeeze(1)
    T, H, W = m.shape

    h_tok = height // (vae_spatial * patch[1])
    w_tok = width // (vae_spatial * patch[2])
    f_lat = (num_frames - 1) // vae_temporal + 1
    f_tok = f_lat // patch[0]

    # Spatial pooling: [T, H, W] -> [T, h_tok, w_tok]
    m = F.adaptive_max_pool2d(m.unsqueeze(1), (h_tok, w_tok)).squeeze(1)

    # Temporal pooling (VAE causal grouping): [T, h_tok, w_tok] -> [f_tok, h_tok, w_tok]
    out = torch.zeros((f_tok, h_tok, w_tok), dtype=m.dtype)
    out[0] = m[min(0, T - 1)]
    for i in range(1, f_tok):
        lo = max(0, min(4 * i - 3, T - 1))
        hi = max(0, min(4 * i, T - 1))
        out[i] = m[lo:hi + 1].amax(dim=0)

    return (out.reshape(-1) > 0.5).float()


def _biased_flex_attention(q, k, v, num_heads, gate, fg, bg, tgate, bg_to_fg):
    """FlexAttention with an additive foreground bias score_mod.

    q, k, v : [B, S, num_heads * head_dim]
    gate    : [num_heads]      (learnable per-head scalar for this layer)
    fg, bg  : [B, S]           (foreground / background indicators)
    tgate   : [B]              (timestep gate)
    """
    q = rearrange(q, "b s (n d) -> b n s d", n=num_heads).contiguous()
    k = rearrange(k, "b s (n d) -> b n s d", n=num_heads).contiguous()
    v = rearrange(v, "b s (n d) -> b n s d", n=num_heads).contiguous()

    gate_f = gate.float()
    fg_f = fg.float()
    bg_f = bg.float()
    tgate_f = tgate.float()

    q_scale = gate_f[None, :, None] * tgate_f[:, None, None] * (
        bg_f[:, None, :] if bg_to_fg else torch.ones_like(bg_f)[:, None, :]
    )
    def score_mod(score, b, h, q_idx, kv_idx):
        return score + q_scale[b, h, q_idx] * fg_f[b, kv_idx]

    out = _FLEX_FN(q, k, v, score_mod=score_mod)
    out = rearrange(out, "b n s d -> b s (n d)", n=num_heads)
    return out


def biased_self_attn_forward(self, x, freqs):
    """Drop-in replacement for `SelfAttention.forward` that applies a foreground
    attention bias when `self._biased_ctx` is set, and is otherwise identical to
    the base implementation.
    """
    q = self.norm_q(self.q(x))
    k = self.norm_k(self.k(x))
    v = self.v(x)
    q = rope_apply(q, freqs, self.num_heads)
    k = rope_apply(k, freqs, self.num_heads)

    ctx = getattr(self, "_biased_ctx", None)
    if ctx is None:
        x = self.attn(q, k, v)
    else:
        fg, bg, tgate, bg_to_fg = ctx
        x = _biased_flex_attention(q, k, v, self.num_heads, self.attn_bias_gate, fg, bg, tgate, bg_to_fg)
    return self.o(x)


def _tgate(timestep, schedule, pow):
    t = timestep.float().reshape(-1)
    if schedule == "constant":
        return torch.ones_like(t)
    return (t / 1000.0).clamp(0.0, 1.0) ** pow


def model_fn_wan_video_biased_attn(
    dit,
    latents=None,
    timestep=None,
    reference_latents=None,
    foreground_mask=None,
    use_unified_sequence_parallel=False,
    **kwargs,
):
    """Thin wrapper around `model_fn_wan_video` that installs the per-block
    foreground-bias context before delegating to the unchanged base forward.

    The foreground token vector comes from the `foreground_mask` kwarg (training)
    or from `dit._biased_fg` (inference). If neither is present, this is a no-op
    passthrough to the base model_fn.
    """
    from ..pipelines.wan_video import model_fn_wan_video

    def _clear_ctx():
        for block in dit.blocks:
            block.self_attn._biased_ctx = None

    fg = foreground_mask
    if fg is None:
        fg = getattr(dit, "_biased_fg", None)

    if fg is None:
        _clear_ctx()
        return model_fn_wan_video(
            dit, latents=latents, timestep=timestep, reference_latents=reference_latents,
            use_unified_sequence_parallel=use_unified_sequence_parallel, **kwargs,
        )

    if use_unified_sequence_parallel:
        raise NotImplementedError("Biased attention does not support unified sequence parallel.")

    cfg = getattr(dit, "_biased_cfg", {"mode": "bg_to_fg", "timestep_schedule": "linear", "timestep_pow": 1.0})
    bg_to_fg = cfg["mode"] == "bg_to_fg"

    device = latents.device
    B = latents.shape[0]
    patch = dit.patch_size
    f_lat, h_lat, w_lat = latents.shape[-3], latents.shape[-2], latents.shape[-1]
    f_tok, h_tok, w_tok = f_lat // patch[0], h_lat // patch[1], w_lat // patch[2]
    n_video = f_tok * h_tok * w_tok

    fg = torch.as_tensor(fg, device=device).float().reshape(-1)
    if fg.numel() != n_video:
        raise ValueError(
            f"foreground_mask token length {fg.numel()} != video tokens {n_video} "
            f"(grid f={f_tok}, h={h_tok}, w={w_tok})."
        )

    R = (h_tok * w_tok) if reference_latents is not None else 0
    S = R + n_video
    fg_full = torch.zeros((S,), device=device)
    bg_full = torch.zeros((S,), device=device)
    fg_full[R:] = fg
    bg_full[R:] = 1.0 - fg
    fg_full = fg_full.unsqueeze(0).expand(B, -1).contiguous()
    bg_full = bg_full.unsqueeze(0).expand(B, -1).contiguous()

    tgate = _tgate(timestep, cfg["timestep_schedule"], cfg["timestep_pow"]).to(device)
    if tgate.numel() == 1 and B > 1:
        tgate = tgate.expand(B).contiguous()

    ctx = (fg_full, bg_full, tgate, bg_to_fg)
    for block in dit.blocks:
        block.self_attn._biased_ctx = ctx
    try:
        out = model_fn_wan_video(
            dit, latents=latents, timestep=timestep, reference_latents=reference_latents,
            use_unified_sequence_parallel=use_unified_sequence_parallel, **kwargs,
        )
    except BaseException:
        _clear_ctx()
        raise
    if torch.is_grad_enabled() and out.requires_grad:
        # Keep ctx alive until gradient is computed during backprop, then clear it
        out.register_hook(
            lambda _grad: torch.autograd.Variable._execution_engine.queue_callback(_clear_ctx)
        )
    else:
        _clear_ctx()
    return out


def enable_biased_attn(
    pipe,
    mode="bg_to_fg",
    timestep_schedule="linear",
    timestep_pow=1.0,
    learnable=True,
    init=0.0,
    compile_flex=True,
):
    """Install foreground-biased self-attention on the pipeline's DiT expert(s).

    Adds a per-(layer, head) `attn_bias_gate` (learnable Parameter or fixed
    buffer), monkeypatches each block's `self_attn.forward`, and swaps
    `pipe.model_fn`. Call this AFTER LoRA injection so gate params are trainable
    and registered under the pipeline `nn.Module` tree.
    """
    global _FLEX_FN
    _FLEX_FN = torch.compile(flex_attention, dynamic=False) if compile_flex else flex_attention

    dits = [d for d in [getattr(pipe, "dit", None), getattr(pipe, "dit2", None)] if d is not None]
    for dit in dits:
        dit._biased_cfg = {
            "mode": mode,
            "timestep_schedule": timestep_schedule,
            "timestep_pow": timestep_pow,
        }
        for block in dit.blocks:
            sa = block.self_attn
            ref_param = next(sa.q.parameters())
            gate = torch.full((sa.num_heads,), float(init), dtype=torch.float32, device=ref_param.device)
            if learnable:
                sa.attn_bias_gate = nn.Parameter(gate)
            else:
                if hasattr(sa, "attn_bias_gate"):
                    del sa.attn_bias_gate
                sa.register_buffer("attn_bias_gate", gate)
            sa._biased_ctx = None
            sa.forward = types.MethodType(biased_self_attn_forward, sa)

    pipe.model_fn = model_fn_wan_video_biased_attn


def load_biased_attn_state(module, ckpt_path):
    """Load `attn_bias_gate` values from a trained checkpoint into `module`
    (a DiT expert). Matches keys by their `blocks.N.self_attn.attn_bias_gate`
    suffix, tolerating any LoRA/peft or `remove_prefix` prefixes.
    """
    from safetensors.torch import load_file

    state_dict = load_file(ckpt_path)
    loaded = 0
    for key, value in state_dict.items():
        if not key.endswith("attn_bias_gate"):
            continue
        idx = key.find("blocks.")
        if idx == -1:
            continue
        submodule_name = key[idx:].rsplit(".", 1)[0]  # blocks.N.self_attn
        submodule = module.get_submodule(submodule_name)
        with torch.no_grad():
            submodule.attn_bias_gate.copy_(value.to(submodule.attn_bias_gate))
        loaded += 1
    print(f"Loaded {loaded} attn_bias_gate tensors from {ckpt_path}")
    return loaded
