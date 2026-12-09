#!/usr/bin/env python3
"""
Export render_depth_chunks_v2 outputs into a ControlVideo-style dataset.

Discovers chunks via {stem}_render_meta.json (written by render_depth_chunks_v2.py).
Each chunk has one task/mode (scene_hands, scene_objects, or hands_objects).

For each chunk with a matching description in results.json:
  - gt video         → clips/target_NNN.mp4   (video)
  - depth video      → clips/depth_NNN.mp4    (control_video)
  - gt first frame   → clips/ref_NNN.png      (reference_image)
  - fg mask npz      → clips/mask_NNN.npz     (foreground_mask)

metadata.csv columns:
  video, control_video, reference_image, prompt, mode, foreground_mask

All clips are processed to exactly 49 frames at 16 fps, rotated 90° clockwise,
and resized to width=832 × height=480.  Short videos are padded by repeating
their last frame.

Usage (from HOIWorld repo root):
  # Single sequence
  python preprocess/hot3d/export_dataset.py \\
    --chunks-dir outputs/P0009_e71e2f24/chunks \\
    --results-json results.json

  # Multiple sequences
  python preprocess/hot3d/export_dataset.py \\
    --data-folder outputs \\
    --results-json results.json

  # Multiple sequences, selected subfolders only
  python preprocess/hot3d/export_dataset.py \\
    --data-folder outputs \\
    --results-json results.json \\
    --subfolders-file subfolders.txt
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
import os
import subprocess
import sys

import cv2
import numpy as np


TARGET_FRAMES = 49
TARGET_FPS = 16
OUT_W, OUT_H = 832, 480
ERROR_PREFIX = "ERROR:"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    src = p.add_mutually_exclusive_group(required=True)
    src.add_argument("--data-folder",
                     help="Root folder with subfolder/chunks/ layout (multi-sequence)")
    src.add_argument("--chunks-dir",
                     help="Single chunks directory with *_render_meta.json")
    p.add_argument("--results-json", required=True,
                   help="JSON/JSONL captions file with file/description entries")
    p.add_argument("--output-root", default="depth_control2v_v2_dataset",
                   help="Root output directory")
    p.add_argument("--project-root", default=None,
                   help="Repo root for relative paths (default: parent of utils/)")
    p.add_argument("--depth-pix-fmt", default="yuv444p",
                   help="Pixel format for depth/control clips (default: yuv444p)")
    p.add_argument("--subfolders-file", default=None,
                   help="Optional .txt file with subfolder names to process "
                        "(one per line; requires --data-folder)")
    return p.parse_args()


def resolve_path(path: str, project_root: str) -> str:
    if os.path.isabs(path):
        return os.path.normpath(path)
    return os.path.normpath(os.path.join(project_root, path))


def load_prompt_map(results_path: str) -> dict[str, str]:
    """Map chunk stem → caption from batch_video_und results (.json or .jsonl)."""
    with open(results_path, encoding="utf-8") as f:
        if results_path.endswith(".jsonl"):
            results = [
                json.loads(line) for line in f if line.strip()
            ]
        else:
            results = json.load(f)

    prompt_map: dict[str, str] = {}
    for entry in results:
        name = os.path.basename(entry["file"])
        if not name.endswith("_gt.mp4"):
            continue
        desc = entry.get("description", "")
        if not desc or desc.startswith(ERROR_PREFIX):
            continue
        stem = name[: -len("_gt.mp4")]
        if stem in prompt_map:
            print(f"[WARN] Duplicate caption for {stem!r}; using latest",
                  file=sys.stderr)
        prompt_map[stem] = desc
    return prompt_map


def load_subfolder_names(path: str) -> set[str]:
    """Load subfolder names from a .txt file (one per line, # comments allowed)."""
    names: set[str] = set()
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            names.add(line)
    if not names:
        print(f"[ERROR] No subfolder names in {path}", file=sys.stderr)
        sys.exit(1)
    return names


def transcode_video(src: str, dst: str, pix_fmt: str = "yuv420p") -> int:
    vf = (
        f"fps={TARGET_FPS},"
        f"tpad=stop_mode=clone:stop=-1,"
        f"transpose=1,"
        f"scale={OUT_W}:{OUT_H},setsar=1"
    )
    cmd = [
        "ffmpeg", "-y", "-i", src,
        "-vf", vf,
        "-frames:v", str(TARGET_FRAMES),
        "-c:v", "libx264", "-pix_fmt", pix_fmt, "-an",
        dst,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True)
    if result.returncode != 0:
        raise RuntimeError(
            f"ffmpeg failed for {os.path.basename(src)}:\n{result.stderr[-2000:]}"
        )
    cap = cv2.VideoCapture(dst)
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) if cap.isOpened() else 0
    cap.release()
    return n


def process_reference_image(src: str, dst: str) -> None:
    img = cv2.imread(src)
    if img is None:
        raise RuntimeError(f"Cannot read image: {src}")
    img = cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE)
    img = cv2.resize(img, (OUT_W, OUT_H), interpolation=cv2.INTER_AREA)
    cv2.imwrite(dst, img)


def process_fg_mask_npz(src: str, dst: str) -> tuple[int, int, int]:
    """
    Subsample to TARGET_FRAMES, rotate 90° CW, resize with nearest-neighbor.
    Returns (T, H, W) of the saved array.
    """
    data = np.load(src)
    if "fg_mask" not in data:
        raise RuntimeError(f"Missing fg_mask key in {src}")
    m = data["fg_mask"].astype(np.uint8)
    if m.ndim == 2:
        m = m[np.newaxis, ...]

    t_src = m.shape[0]
    if t_src == 0:
        raise RuntimeError(f"Empty fg_mask in {src}")

    if t_src >= TARGET_FRAMES:
        idx = np.linspace(0, t_src - 1, TARGET_FRAMES).astype(int)
        m = m[idx]
    else:
        pad = np.repeat(m[-1:], TARGET_FRAMES - t_src, axis=0)
        m = np.concatenate([m, pad], axis=0)

    out_frames = []
    for frame in m:
        rotated = np.rot90(frame, k=-1, axes=(0, 1))
        resized = cv2.resize(
            rotated, (OUT_W, OUT_H), interpolation=cv2.INTER_NEAREST,
        )
        out_frames.append((resized > 0).astype(np.uint8))

    stacked = np.stack(out_frames, axis=0)
    np.savez_compressed(dst, fg_mask=stacked, fg_mask_semantics=data.get(
        "fg_mask_semantics", "uint8 0=background 1=foreground_mesh",
    ))
    return stacked.shape


def load_chunk_metas(chunks_dir: str) -> list[dict]:
    """Load and validate v2 render meta sidecars, sorted by stem."""
    metas: list[dict] = []
    pattern = os.path.join(chunks_dir, "*_render_meta.json")
    for meta_path in sorted(glob.glob(pattern)):
        with open(meta_path, encoding="utf-8") as f:
            meta = json.load(f)
        stem = meta.get("stem")
        mode = meta.get("task") or meta.get("mode")
        if not stem or not mode:
            print(f"[WARN] {os.path.basename(meta_path)}: missing stem/task; skipping",
                  file=sys.stderr)
            continue

        depth_name = meta.get("depth_video", f"{stem}_depth.mp4")
        gt_name = meta.get("gt_video", f"{stem}_gt.mp4")
        ref_name = meta.get("reference_image", f"{stem}_gt_frame0.png")
        fg_mask_name = meta.get("fg_mask_npz", f"{stem}_fg_mask.npz")

        missing = [
            name for name in (depth_name, gt_name, ref_name, fg_mask_name)
            if not os.path.isfile(os.path.join(chunks_dir, name))
        ]
        if missing:
            print(f"[WARN] {stem}: missing {missing}; skipping", file=sys.stderr)
            continue

        metas.append({
            "stem": stem,
            "mode": mode,
            "chunks_dir": chunks_dir,
            "depth_path": os.path.join(chunks_dir, depth_name),
            "gt_path": os.path.join(chunks_dir, gt_name),
            "ref_path": os.path.join(chunks_dir, ref_name),
            "fg_mask_path": os.path.join(chunks_dir, fg_mask_name),
            "meta_path": meta_path,
            "raw_meta": meta,
        })
    return metas


def load_all_chunk_metas(
    data_folder: str,
    subfolders: set[str] | None = None,
) -> list[dict]:
    """Discover chunks under data_folder/*/chunks/, optionally filtered."""
    metas: list[dict] = []
    found_subfolders: set[str] = set()
    for chunks_dir in sorted(glob.glob(os.path.join(data_folder, "*", "chunks"))):
        if not os.path.isdir(chunks_dir):
            continue
        subfolder = os.path.basename(os.path.dirname(chunks_dir))
        if subfolders is not None and subfolder not in subfolders:
            continue
        found_subfolders.add(subfolder)
        metas.extend(load_chunk_metas(chunks_dir))

    if subfolders is not None:
        for name in sorted(subfolders - found_subfolders):
            print(f"[WARN] Subfolder {name!r} not found under {data_folder}",
                  file=sys.stderr)

    return metas


def main() -> None:
    args = parse_args()
    script_dir = os.path.dirname(os.path.abspath(__file__))
    project_root = args.project_root or os.path.dirname(os.path.dirname(script_dir))

    results_path = resolve_path(args.results_json, project_root)
    if not os.path.isfile(results_path):
        print(f"[ERROR] Captions file not found: {results_path}", file=sys.stderr)
        sys.exit(1)

    prompt_map = load_prompt_map(results_path)

    subfolders: set[str] | None = None
    if args.subfolders_file:
        if not args.data_folder:
            print("[ERROR] --subfolders-file requires --data-folder", file=sys.stderr)
            sys.exit(1)
        subfolders_path = resolve_path(args.subfolders_file, project_root)
        if not os.path.isfile(subfolders_path):
            print(f"[ERROR] Subfolders file not found: {subfolders_path}",
                  file=sys.stderr)
            sys.exit(1)
        subfolders = load_subfolder_names(subfolders_path)
        print(f"[info] Processing {len(subfolders)} subfolder(s) from "
              f"{subfolders_path}")

    if args.data_folder:
        data_folder = resolve_path(args.data_folder, project_root)
        if not os.path.isdir(data_folder):
            print(f"[ERROR] Not a directory: {data_folder}", file=sys.stderr)
            sys.exit(1)
        chunk_metas = load_all_chunk_metas(data_folder, subfolders)
        if subfolders is not None:
            source_label = f"{data_folder}/{{{', '.join(sorted(subfolders))}}}/chunks/"
        else:
            source_label = f"{data_folder}/*/chunks/"
    else:
        chunks_dir = resolve_path(args.chunks_dir, project_root)
        if not os.path.isdir(chunks_dir):
            print(f"[ERROR] Not a directory: {chunks_dir}", file=sys.stderr)
            sys.exit(1)
        chunk_metas = load_chunk_metas(chunks_dir)
        source_label = chunks_dir

    if not chunk_metas:
        print(f"[ERROR] No valid chunks found under {source_label}", file=sys.stderr)
        sys.exit(1)

    entries = [m for m in chunk_metas if m["stem"] in prompt_map]
    skipped = len(chunk_metas) - len(entries)
    if skipped:
        print(f"[WARN] Skipped {skipped} chunk(s) without a caption",
              file=sys.stderr)

    if not entries:
        print("[ERROR] No valid v2 chunks found.", file=sys.stderr)
        sys.exit(1)

    out_base = os.path.normpath(os.path.join(project_root, args.output_root))
    clips_dir = os.path.join(out_base, "clips")
    meta_dir = os.path.join(out_base, "chunk_meta")
    os.makedirs(clips_dir, exist_ok=True)
    os.makedirs(meta_dir, exist_ok=True)

    mode_counts: dict[str, int] = {}
    for e in entries:
        mode_counts[e["mode"]] = mode_counts.get(e["mode"], 0) + 1

    print(f"Found {len(entries)} valid chunks from {source_label} → {out_base}")
    print("Mode distribution:", ", ".join(f"{k}={v}" for k, v in sorted(mode_counts.items())))
    print()

    csv_path = os.path.join(out_base, "metadata.csv")
    with open(csv_path, "w", newline="", encoding="utf-8") as csv_f:
        writer = csv.writer(csv_f)
        writer.writerow([
            "video", "control_video", "reference_image", "prompt", "mode",
            "foreground_mask",
        ])

        for i, entry in enumerate(entries, start=1):
            idx = f"{i:03d}"
            stem = entry["stem"]
            mode = entry["mode"]
            prompt = prompt_map[stem]

            dst_target = os.path.join(clips_dir, f"target_{idx}.mp4")
            dst_depth = os.path.join(clips_dir, f"depth_{idx}.mp4")
            dst_ref = os.path.join(clips_dir, f"ref_{idx}.png")
            dst_mask = os.path.join(clips_dir, f"mask_{idx}.npz")
            dst_meta = os.path.join(meta_dir, f"{idx}.json")

            try:
                n_gt = transcode_video(entry["gt_path"], dst_target)
                n_depth = transcode_video(
                    entry["depth_path"], dst_depth, pix_fmt=args.depth_pix_fmt,
                )
                process_reference_image(entry["ref_path"], dst_ref)
                mask_shape = process_fg_mask_npz(entry["fg_mask_path"], dst_mask)
            except RuntimeError as e:
                print(f"[ERROR] {e}", file=sys.stderr)
                sys.exit(1)

            export_meta = {
                **entry["raw_meta"],
                "export_index": idx,
                "video": f"clips/target_{idx}.mp4",
                "control_video": f"clips/depth_{idx}.mp4",
                "reference_image": f"clips/ref_{idx}.png",
                "foreground_mask": f"clips/mask_{idx}.npz",
                "prompt": prompt,
                "mode": mode,
            }
            with open(dst_meta, "w", encoding="utf-8") as mf:
                json.dump(export_meta, mf, indent=2)

            writer.writerow([
                f"clips/target_{idx}.mp4",
                f"clips/depth_{idx}.mp4",
                f"clips/ref_{idx}.png",
                prompt,
                mode,
                f"clips/mask_{idx}.npz",
            ])
            print(f"  [{idx}] {stem}  mode={mode}  gt={n_gt}f  depth={n_depth}f  "
                  f"mask={mask_shape}")

    print(f"\nDone: {len(entries)} entries → {csv_path}")


if __name__ == "__main__":
    main()
