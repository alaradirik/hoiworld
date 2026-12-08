"""
HOIWorld inference on a dataset of peeled control videos.

Loads both Wan2.2-Fun-A14B-Control experts, installs action-biased attention,
loads the per-expert HOIWorld LoRA and the per-(layer, head) attention gates,
and for each sample pools the action mask to DiT tokens before generation.
Saves per-sample control / gt / pred MP4s, the reference frame, and an ffmpeg
side-by-side comparison (control | gt | pred).

Usage (run from the repo root):
    python scripts/inference.py \
        --wan_root /path/to/Wan2.2-Fun-A14B-Control \
        --data_base /path/to/dataset \
        --data_meta /path/to/dataset/metadata.csv \
        --mode scene_hands
"""

import os
import json
import argparse
import glob

import numpy as np
import pandas as pd
import torch
from PIL import Image

from diffsynth.utils.data import VideoData, save_video
from diffsynth.pipelines.wan_video import WanVideoPipeline, ModelConfig
from diffsynth.models.wan_video_dit_biased_attn import enable_biased_attn, load_biased_attn_state, pool_fg_mask_to_tokens


NEGATIVE_PROMPT = (
    "色调艳丽，过曝，静态，细节模糊不清，字幕，风格，作品，画作，画面，静止，"
    "整体发灰，最差质量，低质量，JPEG压缩残留，丑陋的，残缺的，多余的手指，"
    "画得不好的手部，画得不好的脸部，畸形的，毁容的，形态畸形的肢体，手指融合，"
    "静止不动的画面，杂乱的背景，三条腿，背景人很多，倒着走"
)


def str2bool(v):
    if isinstance(v, bool):
        return v
    return str(v).lower() in ("1", "true", "yes", "y", "t")


def resolve_dit_weight_path(wan_root: str, noise_subdir: str) -> str | list[str]:
    """Return path(s) for a DiT expert (single file or sharded glob)."""
    folder = os.path.join(wan_root, noise_subdir)
    shards = sorted(glob.glob(os.path.join(folder, "diffusion_pytorch_model*.safetensors")))
    if not shards:
        raise FileNotFoundError(f"No diffusion weights found under {folder}")
    return shards if len(shards) > 1 else shards[0]


def abs_path(base: str, p: str) -> str:
    return p if os.path.isabs(p) else os.path.join(base, p)


def load_video_frames(path: str, num_frames: int, height: int, width: int) -> list[Image.Image]:
    vd = VideoData(video_file=path, height=height, width=width)
    n = min(num_frames, len(vd))
    frames = [vd[i] for i in range(n)]
    while len(frames) < num_frames:
        frames.append(frames[-1])
    return frames


def load_reference_image(path: str, height: int, width: int, data_base: str) -> Image.Image:
    path = abs_path(data_base, path)
    ext = os.path.splitext(path)[1].lower()
    if ext in (".png", ".jpg", ".jpeg", ".webp"):
        return Image.open(path).convert("RGB").resize((width, height))
    return VideoData(video_file=path, height=height, width=width)[0]


def build_pipeline(device: str, wan_root: str) -> WanVideoPipeline:
    high_noise = resolve_dit_weight_path(wan_root, "high_noise_model")
    low_noise = resolve_dit_weight_path(wan_root, "low_noise_model")
    model_configs = [
        ModelConfig(path=high_noise),
        ModelConfig(path=low_noise),
        ModelConfig(path=os.path.join(wan_root, "models_t5_umt5-xxl-enc-bf16.pth")),
        ModelConfig(path=os.path.join(wan_root, "Wan2.1_VAE.pth")),
    ]
    return WanVideoPipeline.from_pretrained(
        torch_dtype=torch.bfloat16,
        device=device,
        model_configs=model_configs,
        tokenizer_config=ModelConfig(path=os.path.join(wan_root, "google/umt5-xxl")),
    )


def set_foreground(pipe: WanVideoPipeline, fg_tokens: torch.Tensor) -> None:
    pipe.dit._biased_fg = fg_tokens
    if getattr(pipe, "dit2", None) is not None:
        pipe.dit2._biased_fg = fg_tokens


def run(args):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(f"Building pipeline on {device} …")
    pipe = build_pipeline(device, args.wan_root)

    enable_biased_attn(
        pipe,
        mode=args.attn_bias_mode,
        timestep_schedule=args.attn_bias_timestep,
        timestep_pow=args.attn_bias_timestep_pow,
        learnable=True,
        init=0.0,
        compile_flex=args.attn_bias_compile,
    )

    high_noise_ckpt = args.high_noise_ckpt
    low_noise_ckpt = args.low_noise_ckpt
    print(f"Loading high-noise LoRA: {high_noise_ckpt}")
    pipe.load_lora(pipe.dit, high_noise_ckpt, alpha=args.lora_alpha)
    print(f"Loading low-noise  LoRA: {low_noise_ckpt}")
    pipe.load_lora(pipe.dit2, low_noise_ckpt, alpha=args.lora_alpha)

    print("Loading attn_bias_gate values …")
    load_biased_attn_state(pipe.dit, high_noise_ckpt)
    load_biased_attn_state(pipe.dit2, low_noise_ckpt)

    samples = pd.read_csv(args.data_meta)
    os.makedirs(args.output_dir, exist_ok=True)

    for idx, (_, row) in enumerate(samples.iterrows()):
        control_path = abs_path(args.data_base, row["control_video"])
        target_path = abs_path(args.data_base, row["video"])

        mode = row["mode"]
        if args.mode != "all" and mode != args.mode:
            continue

        ref_path = row["reference_image"]
        mask_path = abs_path(args.data_base, row["foreground_mask"])
        prompt = row.get("prompt", "")
        print(
            f"\n[{idx + 1}/{len(samples)}] control={control_path}  "
            f"ref={ref_path}  mask={mask_path}  prompt='{prompt}'"
        )

        # Name outputs after the source clip stem when chunk metadata is available.
        stem = os.path.splitext(os.path.basename(target_path))[0]
        video_id = stem.split("_")[-1]
        chunk_meta = os.path.join(args.data_base, "chunk_meta", f"{video_id}.json")
        if os.path.exists(chunk_meta):
            with open(chunk_meta, "r") as f:
                stem = json.load(f)["stem"]
        out_depth = os.path.join(args.output_dir, f"{stem}_depth.mp4")
        out_gt = os.path.join(args.output_dir, f"{stem}_gt.mp4")
        out_pred = os.path.join(args.output_dir, f"{stem}_pred.mp4")
        out_ref = os.path.join(args.output_dir, f"{stem}_ref.png")
        if os.path.exists(out_ref):
            continue

        control_frames = load_video_frames(
            control_path, args.num_frames, args.height, args.width
        )
        target_frames = load_video_frames(
            target_path, args.num_frames, args.height, args.width
        )
        reference_image = load_reference_image(ref_path, args.height, args.width, args.data_base)

        fg_tokens = pool_fg_mask_to_tokens(
            np.load(mask_path)["fg_mask"], args.num_frames, args.height, args.width
        ).to(device)
        set_foreground(pipe, fg_tokens)

        video = pipe(
            prompt=prompt,
            negative_prompt=NEGATIVE_PROMPT,
            control_video=control_frames,
            reference_image=reference_image,
            height=args.height,
            width=args.width,
            num_frames=args.num_frames,
            num_inference_steps=args.num_steps,
            cfg_scale=args.cfg_scale,
            seed=args.seed + idx,
            tiled=True,
        )


        save_video(control_frames, out_depth, fps=args.fps, quality=5)
        save_video(target_frames, out_gt, fps=args.fps, quality=5)
        save_video(video, out_pred, fps=args.fps, quality=5)
        reference_image.save(out_ref)
        print(f"  saved: {out_depth}  |  {out_gt}  |  {out_pred}  |  {out_ref}")

        comparison = os.path.join(args.output_dir, f"{stem}_comparison.mp4")
        os.system(
            f'ffmpeg -y -loglevel error '
            f'-i "{out_depth}" -i "{out_gt}" -i "{out_pred}" '
            f'-filter_complex "[0][1][2]hstack=inputs=3" '
            f'"{comparison}"'
        )
        if os.path.exists(comparison):
            print(f"  comparison (depth | gt | pred): {comparison}")

    print("\nDone.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run HOIWorld (Wan2.2-Fun-A14B-Control + LoRA + action-biased attention) on a dataset."
    )
    parser.add_argument("--wan_root", type=str, required=True,
                        help="Directory of the base Wan2.2-Fun-A14B-Control weights.")
    parser.add_argument("--high_noise_ckpt", type=str,
                        default="checkpoints/HOIWorld/HOIWorld_high_noise_lora/step-40000.safetensors")
    parser.add_argument("--low_noise_ckpt", type=str,
                        default="checkpoints/HOIWorld/HOIWorld_low_noise_lora/step-40000.safetensors")
    parser.add_argument("--lora_alpha", type=float, default=1.0)
    parser.add_argument("--data_base", type=str, required=True,
                        help="Dataset root; relative paths in metadata.csv are resolved against it.")
    parser.add_argument("--data_meta", type=str, required=True, help="Path to metadata.csv.")
    parser.add_argument("--num_frames", type=int, default=49)
    parser.add_argument("--height", type=int, default=480)
    parser.add_argument("--width", type=int, default=832)
    parser.add_argument("--num_steps", type=int, default=50)
    parser.add_argument("--cfg_scale", type=float, default=5.0)
    parser.add_argument("--fps", type=int, default=15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--mode", type=str, default="scene_hands", choices=["all", "scene_hands", "scene_objects", "hands_objects"])
    parser.add_argument("--attn_bias_mode", type=str, default="bg_to_fg", choices=["bg_to_fg", "key_fg"])
    parser.add_argument("--attn_bias_timestep", type=str, default="linear", choices=["linear", "constant"])
    parser.add_argument("--attn_bias_timestep_pow", type=float, default=1.0)
    parser.add_argument("--attn_bias_compile", type=str2bool, default=True,
                        help="torch.compile the flex_attention call. Required to avoid materializing the full N*N "
                             "score matrix (eager flex_attention OOMs at video resolution).")
    parser.add_argument("--output_dir", type=str, default="outputs/hoiworld")
    run(parser.parse_args())
