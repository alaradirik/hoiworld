#!/usr/bin/env python3
"""
Run Pi3X on the first frame of each chunk of a HOT3D Aria sequence,
saving one .npz per chunk.  The .npz files are consumed by render_chunks.py.

Pi3X is loaded once and reused across all chunks.
Structure mirrors pi3_infer_frame.py as closely as possible.
Timestamps are kept at the native VRS fps (30 fps) — no subsampling.

With --remove-hands, SAM3-litetext segments hands in the first frame and
removes the corresponding Pi3 points from the saved mask, so render_chunks.py
receives a point cloud that is already free of hand geometry.

Usage (from HOIWorld repo root):
  python preprocess/hot3d/pi3_infer_chunks.py \\
    --vrs ../data/hot3d/hot3d/dataset/P0003_c701bd11/recording.vrs \\
    --camera-models ../data/hot3d/hot3d/dataset/P0003_c701bd11/camera_models.json

  # With hand removal:
  python pi3_infer_chunks.py \\
    --vrs ../data/hot3d/hot3d/dataset/P0003_c701bd11/recording.vrs \\
    --camera-models ../data/hot3d/hot3d/dataset/P0003_c701bd11/camera_models.json \\
    --remove-hands

Saved .npz keys (same schema as pi3_infer_frame.py):
  local_points  (H, W, 3)  – camera-frame 3D points
  mask          (H, W)     – validity mask (conf > 0.1, not depth edge, no hands)
  image         (H, W, 3)  – RGB float [0, 1] at Pi3X output resolution
  aria_pinhole_K (3, 3)    – Aria pinhole K at native resolution
  first_frame_timestamp_ns  int64 – TIME_CODE timestamp of the chunk's first frame
  chunk_timestamps_ns       (N,) int64 – all timestamps for this chunk (native fps)
  metric        scalar      – Pi3X metric scale
  scale_mask    (H, W)     – validity before SAM3 hand removal (for metric alignment)
"""

import argparse
import math
import os
import sys
import time
from pathlib import Path

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoModel, AutoProcessor

from preprocess.core.chunking import make_chunks
from preprocess.hot3d.aria import load_aria_rgb_calibration
from preprocess.hot3d.paths import ensure_third_party_paths

ensure_third_party_paths()

from pi3.models.pi3x import Pi3X
from pi3.utils.geometry import depth_edge

PATCH_SIZE = 14
PIXEL_LIMIT = 255_000
RGB_STREAM_ID = "214-1"


# ---------------------------------------------------------------------------
# Helpers – same as pi3_infer_frame.py
# ---------------------------------------------------------------------------

def resize_to_patch_multiple(img_np: np.ndarray) -> np.ndarray:
    """Mirrors Pi3's load_images_as_tensor resize logic exactly."""
    H_orig, W_orig = img_np.shape[:2]
    total = W_orig * H_orig
    scale = math.sqrt(PIXEL_LIMIT / total) if total > 0 else 1.0
    W_t, H_t = W_orig * scale, H_orig * scale
    k = round(W_t / PATCH_SIZE)
    m = round(H_t / PATCH_SIZE)
    while (k * PATCH_SIZE) * (m * PATCH_SIZE) > PIXEL_LIMIT:
        if k / m > W_t / H_t:
            k -= 1
        else:
            m -= 1
    TARGET_W = max(1, k) * PATCH_SIZE
    TARGET_H = max(1, m) * PATCH_SIZE
    if TARGET_W == W_orig and TARGET_H == H_orig:
        return img_np
    pil = Image.fromarray(img_np).resize((TARGET_W, TARGET_H), Image.Resampling.LANCZOS)
    return np.array(pil)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--vrs", required=True,
                   help="Path to Aria VRS file (recording.vrs)")
    p.add_argument("--camera-models", required=True,
                   help="Path to Aria camera_models.json")
    p.add_argument("--output-dir", required=True,
                   help="Directory for per-chunk Pi3 .npz files")
    p.add_argument("--chunk-frames", type=int, default=92,
                   help="Frames per chunk at native VRS fps (default: 121 ≈ 2.7 s at 30 fps)")
    p.add_argument("--overlap", type=int, default=16,
                   help="Overlap frames between chunks (default: 16)")
    p.add_argument("--device", default="cuda", choices=["cuda", "cpu"])
    p.add_argument("--ckpt", default=None,
                   help="Local Pi3X checkpoint; if omitted, downloads from HF")
    p.add_argument("--remove-hands", action="store_true",
                   help="Use SAM3-litetext to segment hands in the first frame "
                        "and remove the corresponding Pi3 points from the mask")
    p.add_argument("--sam3-model", default="vil-uob/sam3-litetext-s0",
                   help="HuggingFace repo or local path for the SAM3 model "
                        "(default: vil-uob/sam3-litetext-s0)")
    p.add_argument("--sam3-device", default="cuda",
                   help="Device for the SAM3 segmentation model (default: cpu). "
                        "Keeping SAM3 on CPU avoids OOM when Pi3X occupies the GPU/MPS. "
                        "Set to 'cuda' or 'mps' only if you have enough VRAM.")
    p.add_argument("--hand-seg-threshold", type=float, default=0.35,
                   help="SAM3 confidence threshold for hand segmentation (default: 0.5)")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    device = torch.device(args.device)

    vrs_dir = os.path.dirname(os.path.abspath(args.vrs))
    seq_name = os.path.basename(vrs_dir)
    os.makedirs(args.output_dir, exist_ok=True)

    # ── 1. Load calibration (same as pi3_infer_frame.py) ────────────────
    print(f"Loading calibration: {args.camera_models}")
    T_device_cam, fisheye_calib, pinhole_calib, aria_pinhole_K = (
        load_aria_rgb_calibration(args.camera_models)
    )
    print(f"  Aria pinhole K: fx={aria_pinhole_K[0,0]:.2f}  "
          f"cx={aria_pinhole_K[0,2]:.1f}  cy={aria_pinhole_K[1,2]:.1f}")

    # ── 2. Open VRS + get timestamps (same as pi3_infer_frame.py) ───────
    from projectaria_tools.core import data_provider as aria_dp
    from projectaria_tools.core.calibration import distort_by_calibration
    from projectaria_tools.core.sensor_data import TimeDomain, TimeQueryOptions
    from projectaria_tools.core.stream_id import StreamId

    print(f"Opening VRS: {args.vrs}")
    vrs_provider = aria_dp.create_vrs_data_provider(args.vrs)
    stream_id = StreamId(RGB_STREAM_ID)
    all_rgb_ts = sorted(
        vrs_provider.get_timestamps_ns(stream_id, TimeDomain.TIME_CODE)
    )
    print(f"  {len(all_rgb_ts):,} RGB frames at native VRS fps")

    # ── 3. Chunk at native fps (no subsampling) ──────────────────────────
    chunks = make_chunks(all_rgb_ts, args.chunk_frames, args.overlap)
    print(f"  {len(chunks)} chunks × {args.chunk_frames} frames (overlap {args.overlap})")

    # ── 4. Load Pi3X model (same as pi3_infer_frame.py) ─────────────────
    print("Loading Pi3X model…")
    if args.ckpt is not None:
        model = Pi3X(use_multimodal=True).eval()
        if args.ckpt.endswith(".safetensors"):
            from safetensors.torch import load_file
            state = load_file(args.ckpt)
        else:
            state = torch.load(args.ckpt, map_location="cpu", weights_only=False)
        model.load_state_dict(state, strict=False)
    else:
        model = Pi3X.from_pretrained("yyfz233/Pi3X").eval()
    model = model.to(device)

    # AMP context (same as pi3_infer_frame.py)
    if device.type == "cuda":
        cap = torch.cuda.get_device_capability()[0]
        amp_dtype = torch.bfloat16 if cap >= 8 else torch.float16
        ctx = torch.amp.autocast("cuda", dtype=amp_dtype)
    else:
        ctx = torch.amp.autocast("cpu", enabled=False)

    print(f"  Device: {device}")

    # ── 4b. Optionally load SAM3 for hand removal ────────────────────────
    sam3_model = None
    sam3_processor = None
    if args.remove_hands:
        sam3_device = args.sam3_device
        print(f"Loading SAM3 model: {args.sam3_model}  (device: {sam3_device})")
        sam3_model = AutoModel.from_pretrained(
            args.sam3_model, device_map=sam3_device,
        )
        sam3_processor = AutoProcessor.from_pretrained(args.sam3_model)
        sam3_model.eval()
        print("  SAM3 loaded.\n")
    else:
        print()

    # ── 5. Process each chunk ────────────────────────────────────────────
    print(f"Processing {len(chunks)} chunks → {args.output_dir}\n")
    t_total = time.time()

    for chunk_id, chunk_ts in enumerate(chunks):
        t0 = time.time()
        ref_ts = chunk_ts[0]
        print(f"── Chunk {chunk_id:04d}  ({len(chunk_ts)} frames, ts={ref_ts}) ──")

        # ── Extract first frame from VRS (same as pi3_infer_frame.py) ───
        image_data = vrs_provider.get_image_data_by_time_ns(
            stream_id, ref_ts, TimeDomain.TIME_CODE, TimeQueryOptions.CLOSEST,
        )
        frame_fish = image_data[0].to_numpy_array()
        if frame_fish.ndim == 2:
            frame_fish = cv2.cvtColor(frame_fish, cv2.COLOR_GRAY2RGB)
        first_frame_timestamp_ns = ref_ts

        # ── Undistort fisheye → pinhole (same as pi3_infer_frame.py) ────
        img_orig = distort_by_calibration(frame_fish, pinhole_calib, fisheye_calib)
        H_orig, W_orig = img_orig.shape[:2]

        # ── Resize to patch-aligned resolution (same as pi3_infer_frame.py) ─
        img_np = resize_to_patch_multiple(img_orig)
        H_pi3, W_pi3 = img_np.shape[:2]

        # ── Scale K for Pi3 resolution (same as pi3_infer_frame.py) ─────
        scale_x = W_pi3 / W_orig
        scale_y = H_pi3 / H_orig
        K_pi3 = aria_pinhole_K.copy()
        K_pi3[0, :] *= scale_x
        K_pi3[1, :] *= scale_y
        K_condition = torch.from_numpy(K_pi3).float().to(device)[None, None]

        img_t = torch.from_numpy(img_np).float() / 255.0
        img_t = img_t.permute(2, 0, 1).unsqueeze(0)    # (1, 3, H, W)
        imgs = img_t.unsqueeze(0).to(device)            # (1, 1, 3, H, W)

        # ── Pi3X inference (same as pi3_infer_frame.py) ─────────────────
        with torch.no_grad(), ctx:
            res = model(imgs, intrinsics=K_condition)

        _, _, H_out, W_out, _ = res["points"].shape

        conf = torch.sigmoid(res["conf"][0, 0, ..., 0])
        non_edge = ~depth_edge(res["local_points"][0, 0, ..., 2], rtol=0.03)
        mask = (conf > 0.1) & non_edge
        scale_mask_np = mask.cpu().numpy()

        img_resized = F.interpolate(
            img_t.to(device), size=(H_out, W_out),
            mode="bilinear", align_corners=False,
        )[0].permute(1, 2, 0).cpu().float().numpy()

        n_valid = int(mask.sum().item())
        print(f"  Pi3X: {n_valid:,} valid points, metric={res['metric'][0].item():.4f}")

        # Free intermediate tensors and flush the accelerator cache before SAM3
        # so peak memory is Pi3X + SAM3 activations, not Pi3X + SAM3 + leftovers.
        del imgs, K_condition
        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif device.type == "mps":
            torch.mps.empty_cache()

        # ── SAM3 hand removal ────────────────────────────────────────────
        # Run on the full-resolution undistorted image (img_orig) for best
        # segmentation quality; request the output mask at Pi3 resolution
        # (H_out × W_out) so it directly indexes the Pi3 point array.
        if sam3_model is not None and sam3_processor is not None:
            pil_img = Image.fromarray(img_orig.astype(np.uint8))
            sam3_inputs = sam3_processor(
                images=pil_img,
                text="hands",
                return_tensors="pt",
            ).to(sam3_model.device)
            with torch.no_grad():
                sam3_outputs = sam3_model(**sam3_inputs)
            target_sizes = [[H_out, W_out]]
            sam3_results = sam3_processor.post_process_instance_segmentation(
                sam3_outputs,
                threshold=args.hand_seg_threshold,
                mask_threshold=args.hand_seg_threshold,
                target_sizes=target_sizes,
            )[0]
            sam3_soft = sam3_processor.post_process_instance_segmentation(
                sam3_outputs,
                threshold=args.hand_seg_threshold,
                mask_threshold=0.0,
                target_sizes=target_sizes,
            )[0]
            hand_mask = torch.zeros(H_out, W_out, dtype=torch.bool,
                                    device=mask.device)
            for seg_mask in sam3_results["masks"]:
                hand_mask |= seg_mask.to(mask.device).bool()
            prob_layers = [
                seg_mask.detach().float().cpu().numpy().squeeze()
                for seg_mask in sam3_soft["masks"]
            ]
            if prob_layers:
                prob_map = np.maximum.reduce(prob_layers)
            else:
                prob_map = np.zeros((H_out, W_out), dtype=np.float32)
            hand_np = hand_mask.cpu().numpy()
            mask_prob_hand = float(prob_map[hand_np].mean()) if hand_np.any() else 0.0
            mask_prob_image = float(prob_map.mean())
            scores = sam3_results.get("scores")
            if scores is not None:
                s = scores.detach().float().cpu().numpy()
                det_score_mean = float(s.mean()) if s.size else 0.0
            else:
                det_score_mean = float("nan")
            n_removed = int((mask & hand_mask).sum().item())
            mask = mask & ~hand_mask
            print(f"  SAM3: {len(sam3_results['masks'])} hand segment(s), "
                  f"avg mask prob={mask_prob_hand:.3f} "
                  f"(image={mask_prob_image:.3f}), "
                  f"avg det score={det_score_mean:.3f}, "
                  f"removed {n_removed:,} points")

        # ── Save .npz (same keys as pi3_infer_frame.py) ─────────────────
        npz_path = os.path.join(args.output_dir, f"{seq_name}_{chunk_id:04d}.npz")
        save_kwargs = dict(
            local_points=res["local_points"][0, 0].cpu().float().numpy(),
            mask=mask.cpu().numpy(),
            scale_mask=scale_mask_np,
            image=img_resized,
            aria_pinhole_K=aria_pinhole_K.astype(np.float64),
            first_frame_timestamp_ns=np.int64(first_frame_timestamp_ns),
            chunk_timestamps_ns=np.array(chunk_ts, dtype=np.int64),
            metric=np.float32(res["metric"][0].cpu().float()),
        )
        np.savez_compressed(npz_path, **save_kwargs)

        elapsed = time.time() - t0
        print(f"  → {os.path.basename(npz_path)}  ({elapsed:.1f}s)")

    total = time.time() - t_total
    print(f"\nDone. {len(chunks)} chunks in {total:.1f}s → {args.output_dir}")


if __name__ == "__main__":
    main()
