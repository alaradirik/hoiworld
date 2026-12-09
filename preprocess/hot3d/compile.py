#!/usr/bin/env python3
"""
Task-aware depth renderer (v2) from Pi3 chunk .npz files.

Three finetuning tasks (--task), one assigned per chunk:
  scene_hands    Pi3 scene + GT hands (occluded-depth-chroma on hands)
  scene_objects  Pi3 scene + GT objects (peeled depth on chunk-moving objects)
  hands_objects  GT hands + moving GT objects only (static removed; see pairing below)

  Chunk-moving objects (world-frame motion above --object-motion-eps-*) get
  occluded-depth-chroma on every frame.  All other objects get regular Open3D
  grayscale depth only.  No utensil/container pairing in scene_objects.

  In hands_objects, static objects are omitted except paired containers (below).

HOT3D utensil->container pairing (hands_objects only; instance.json):
  Moving spoon_wooden / spatula_red / potato_masher also renders bowl and
  plate_bamboo if present, with occluded-depth-chroma even when the container
  stays static.

If a chunk is assigned hands_objects but no object moves, it falls back to
scene_hands.  scene_objects skips chunks with no chunk-moving objects (no
fallback); all other chunks are rendered in order.

Use --output-dir to write renders elsewhere (Pi3 .npz inputs still read from
--chunks-dir).  Use --regular-depth-only for Open3D grayscale depth without
WBOIT peeled/chroma overlays (scene_objects motion skip unchanged).

Output depth video: {stem}_depth.mp4 (mode stored in {stem}_render_meta.json).

Always applies occluded-depth-chroma for overlaid moving geometry.  Also writes
GT RGB video, first-frame PNG, per-chunk foreground mask .npz (task-aware mesh
raycast, uint8 0=background 1=foreground), optional B&W preview .mp4 with
--debug, render meta JSON, and appends to render_v2_manifest.jsonl.

Export with utils/export_depth_control_dataset_v2.py (includes mode in metadata.csv).

Each chunk gets exactly one task.  Default ``--task paper`` assigns modes per
clip: 45% scene_hands, 45% scene_objects, 10% hands_objects (deterministic from
``--task-seed`` and chunk stem), matching HOIWorld training (supplement A.2).

RENDERING BACKEND
-----------------
This version uses Open3D's GPU-accelerated headless renderer
(open3d.visualization.rendering.OffscreenRenderer, Filament + EGL) instead of
the legacy GLFW Visualizer.  Run it directly on a headless server WITHOUT
xvfb-run:

    python render_depth_chunks.py --chunks-dir ... --sequence-folder ... \\
        --vrs ... --task all

Requires an Open3D build with GPU/Filament offscreen support and EGL wired up
(verify with: python -c "import open3d as o3d;
o3d.visualization.rendering.OffscreenRenderer(64,64)").  Assumes Open3D >= 0.16
for render_to_depth_image(z_in_view_space=True), which returns metric view-space
Z in meters (background = inf); the downstream depth logic depends on this.

Usage (from HOIWorld repo root):
  python preprocess/hot3d/compile.py \\
    --chunks-dir outputs/P0009_02511c2f/chunks \\
    --sequence-folder /data/hot3d/P0009_02511c2f \\
    --vrs /data/hot3d/P0009_02511c2f/recording.vrs \\
    --task paper
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import sys
import time
from pathlib import Path
from types import SimpleNamespace

_REPO_ROOT = str(Path(__file__).resolve().parents[2])
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from preprocess.hot3d.paths import HOT3D_TOOLKIT, ensure_third_party_paths

ensure_third_party_paths()

# Silence the harmless "XDG_RUNTIME_DIR not set" warning from EGL/Filament.
os.environ.setdefault("XDG_RUNTIME_DIR", "/tmp/runtime-open3d")
try:
    os.makedirs(os.environ["XDG_RUNTIME_DIR"], mode=0o700, exist_ok=True)
except OSError:
    pass

import cv2
import numpy as np
import open3d as o3d
import open3d.visualization.rendering as rendering
from projectaria_tools.core import data_provider as aria_dp
from projectaria_tools.core.calibration import distort_by_calibration
from projectaria_tools.core.sensor_data import TimeDomain, TimeQueryOptions
from projectaria_tools.core.sophus import SE3
from projectaria_tools.core.stream_id import StreamId

RGB_STREAM_ID = "214-1"

from data_loaders.HeadsetPose3dProvider import load_headset_pose_provider_from_csv
from data_loaders.loader_hand_poses import Handedness
from data_loaders.loader_object_library import load_object_library
from data_loaders.ObjectPose3dProvider import load_pose_data_provider_from_csv
from data_loaders.UmeTrackHandDataProvider import (
    UmeTrackHandDataProvider,
    skin_vertices,
)

from preprocess.core.scale import estimate_pi3_scale
from preprocess.core.task_sampling import assign_task_for_chunk
from preprocess.hot3d.aria import load_aria_rgb_calibration
from preprocess.hot3d.hot3d_objects import (
    FG_MASK_SEMANTICS,
    classify_moving_object_uids,
    find_object_library,
    load_scene_object_map,
    load_trimesh_objects,
    prepare_fg_raycast,
    present_object_uids,
    resolve_object_render_sets,
    save_fg_mask_npz,
    write_fg_mask_preview_mp4,
)

try:
    from dataset_api import Hot3dDataProvider

    _HOT3D_API_OK = True
except ImportError:
    _HOT3D_API_OK = False

try:
    import trimesh  # noqa: F401

    _TRIMESH_OK = True
except ImportError:
    _TRIMESH_OK = False

ALL_TASKS = ("scene_hands", "scene_objects", "hands_objects")

SKIN_COLOR = np.array([0.83, 0.66, 0.47])
OBJECT_COLOR = np.array([0.55, 0.55, 0.55])

EPS_LAYER = 1e-3
MAX_MESH_LAYERS = 12


_COLORMAPS = {
    "turbo": cv2.COLORMAP_TURBO,
    "jet": cv2.COLORMAP_JET,
    "viridis": cv2.COLORMAP_VIRIDIS,
    "magma": cv2.COLORMAP_MAGMA,
    "inferno": cv2.COLORMAP_INFERNO,
}


# ---------------------------------------------------------------------------
# Task helpers
# ---------------------------------------------------------------------------

def task_flags(task: str) -> dict[str, bool]:
    return {
        "scene_hands": {"includes_scene": True, "includes_hands": True, "includes_objects": False},
        "scene_objects": {"includes_scene": True, "includes_hands": False, "includes_objects": True},
        "hands_objects": {"includes_scene": False, "includes_hands": True, "includes_objects": True},
    }[task]


def run_needs_hands(task_arg: str) -> bool:
    if task_arg in ("paper", "cycle"):
        return True
    return task_flags(task_arg)["includes_hands"]


def run_needs_objects(task_arg: str) -> bool:
    if task_arg in ("paper", "cycle"):
        return True
    return task_flags(task_arg)["includes_objects"]


# ---------------------------------------------------------------------------
# Calibration / geometry helpers
# ---------------------------------------------------------------------------

def se3_to_matrix(pose: SE3) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = pose.rotation().to_matrix()
    mat[:3, 3] = pose.translation()
    return mat


def make_hidden_verts(n_verts: int) -> np.ndarray:
    v = np.zeros((max(n_verts, 1), 3), dtype=np.float64)
    v[:, 2] = -1000.0
    return v


def depth_to_rgb_frame(depth_np: np.ndarray) -> np.ndarray:
    valid = (depth_np > 0) & np.isfinite(depth_np)
    frame_u8 = np.zeros(depth_np.shape, dtype=np.uint8)
    if valid.any():
        lo = float(np.percentile(depth_np[valid], 2))
        hi = float(np.percentile(depth_np[valid], 98))
        if hi <= lo:
            hi = lo + 1.0
        norm = np.clip(1.0 - (depth_np - lo) / (hi - lo + 1e-6), 0.0, 1.0)
        norm[~valid] = 0.0
        frame_u8 = (norm * 255).astype(np.uint8)
    return np.stack([frame_u8, frame_u8, frame_u8], axis=-1)


def build_colormap_lut_rgb(name: str) -> np.ndarray:
    cmap = _COLORMAPS.get(name, cv2.COLORMAP_TURBO)
    ramp = np.arange(256, dtype=np.uint8).reshape(256, 1)
    lut_bgr = cv2.applyColorMap(ramp, cmap)
    return cv2.cvtColor(lut_bgr, cv2.COLOR_BGR2RGB).reshape(256, 3)


def depth_percentile_range(depth_np: np.ndarray):
    valid = (depth_np > 0) & np.isfinite(depth_np)
    if not valid.any():
        return None
    lo = float(np.percentile(depth_np[valid], 2))
    hi = float(np.percentile(depth_np[valid], 98))
    if hi <= lo:
        hi = lo + 1.0
    return lo, hi


def build_raycasting_scene(mesh_list: list[tuple[np.ndarray, np.ndarray]]):
    """Build RaycastingScene from (verts, faces) pairs with heterogeneous topology."""
    scene = o3d.t.geometry.RaycastingScene()
    for verts, faces in mesh_list:
        if len(verts) == 0 or len(faces) == 0:
            continue
        tri_u32 = np.ascontiguousarray(faces.astype(np.uint32))
        scene.add_triangles(
            o3d.core.Tensor(np.ascontiguousarray(verts.astype(np.float32))),
            o3d.core.Tensor(tri_u32),
        )
    return scene


def make_pinhole_rays(K, extrinsic, width: int, height: int):
    rays = o3d.t.geometry.RaycastingScene.create_rays_pinhole(
        o3d.core.Tensor(np.ascontiguousarray(K, dtype=np.float64)),
        o3d.core.Tensor(np.ascontiguousarray(extrinsic, dtype=np.float64)),
        width, height,
    )
    rays_np = rays.numpy()
    return rays_np[..., :3].copy(), rays_np[..., 3:6].copy()


def wboit_occluded_meshes(scene, origins, dirs, R2, tz, lut01,
                          lo, hi, base_alpha, max_layers: int = MAX_MESH_LAYERS,
                          *, color_front_layer: bool = False):
    """
    Weighted-blended order-independent transparency over stacked mesh layers.

    Optimised: a ray that misses a layer can never hit a deeper one (the scene is
    static), so after each cast we keep only the rays that are still hitting and
    cast just those next time.  Layer 0 covers the full image; every subsequent
    layer only touches the shrinking set of mesh-covered pixels, so deep layers
    become nearly free.  This is algebraically identical to casting all rays every
    layer (missed rays contributed zero weight anyway) -- output matches the old
    full-cast version to float rounding.
    """
    H, W = origins.shape[:2]
    N = H * W
    denom = (hi - lo) + 1e-6

    o = np.ascontiguousarray(origins.reshape(N, 3).astype(np.float32))
    d = np.ascontiguousarray(dirs.reshape(N, 3).astype(np.float32))
    R2 = np.asarray(R2, dtype=np.float64)

    accum_rgb = np.zeros((N, 3), dtype=np.float64)
    accum_w = np.zeros(N, dtype=np.float64)
    reveal = np.ones(N, dtype=np.float64)

    active = np.arange(N)          # global indices of rays still in flight
    cur = o.copy()                 # current ray origin per pixel (advances past hits)

    for layer in range(max_layers):
        if active.size == 0:
            break
        oa = cur[active]
        da = d[active]
        rays = o3d.core.Tensor(
            np.ascontiguousarray(np.concatenate([oa, da], axis=-1))
        )
        t = scene.cast_rays(rays)["t_hit"].numpy()
        hit = np.isfinite(t)
        if not hit.any():
            break

        gidx = active[hit]                 # global indices that hit this layer
        oh = oa[hit]
        dh = da[hit]
        pts = oh + t[hit][:, None] * dh
        z = pts @ R2 + tz                  # planar (view-space) Z, meters

        if layer == 0 and color_front_layer:
            norm = np.clip((z - lo) / denom, 0.0, 1.0)
            col = lut01[(norm * 255.0).astype(np.int32)]
            accum_rgb[gidx] += col
            accum_w[gidx] += 1.0
            reveal[gidx] = 0.0
        elif layer > 0:
            norm = np.clip((z - lo) / denom, 0.0, 1.0)
            col = lut01[(norm * 255.0).astype(np.int32)]
            w = base_alpha * (0.1 + 0.9 * (1.0 - norm))
            accum_rgb[gidx] += col * w[:, None]
            accum_w[gidx] += w
            reveal[gidx] *= (1.0 - base_alpha)

        cur[gidx] = pts + dh * EPS_LAYER   # nudge past this surface
        active = gidx                      # only still-hitting rays continue

    coverage = (1.0 - reveal).reshape(H, W)
    color01 = (accum_rgb / np.maximum(accum_w, 1e-6)[:, None]).reshape(H, W, 3)
    return color01, coverage


def inject_occluded_chroma(frame_rgb, color01, coverage, saturation,
                           mode: str = "composite", min_luma: int = 0,
                           coverage_eps: float = 1e-3):
    mask = coverage > coverage_eps
    if not mask.any():
        return frame_rgb

    color255 = (np.clip(color01, 0.0, 1.0) * 255.0).astype(np.float32)
    strength = np.clip(saturation * coverage, 0.0, 1.0).astype(np.float32)

    if mode == "composite":
        a = strength[..., None]
        out = (1.0 - a) * frame_rgb.astype(np.float32) + a * color255
        out = np.where(mask[..., None], out, frame_rgb.astype(np.float32))
        return np.clip(out, 0, 255).astype(np.uint8)

    ycrcb = cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2YCrCb).astype(np.float32)
    tgt = cv2.cvtColor(color255.astype(np.uint8), cv2.COLOR_RGB2YCrCb).astype(np.float32)
    cr = 128.0 + strength * (tgt[..., 1] - 128.0)
    cb = 128.0 + strength * (tgt[..., 2] - 128.0)
    ycrcb[..., 1] = np.where(mask, cr, ycrcb[..., 1])
    ycrcb[..., 2] = np.where(mask, cb, ycrcb[..., 2])
    if mode == "midgray":
        y_mid = (1.0 - strength) * ycrcb[..., 0] + strength * 128.0
        ycrcb[..., 0] = np.where(mask, y_mid, ycrcb[..., 0])
    if min_luma > 0:
        ycrcb[..., 0] = np.where(mask & (ycrcb[..., 0] < min_luma),
                                 float(min_luma), ycrcb[..., 0])
    ycrcb = np.clip(ycrcb, 0, 255).astype(np.uint8)
    return cv2.cvtColor(ycrcb, cv2.COLOR_YCrCb2RGB)


# ---------------------------------------------------------------------------
# Hand / object caches (PyTorch before OpenGL)
# ---------------------------------------------------------------------------

def build_hand_verts_cache(
    hand_provider: UmeTrackHandDataProvider,
    chunk_ts: list[int],
    T_cam0_world: np.ndarray,
    chunk_label: str = "",
) -> dict:
    import torch
    torch.set_num_threads(1)
    hand_verts_cache: dict = {ts: {} for ts in chunk_ts}
    n_ts = len(chunk_ts)
    label = f" ({chunk_label})" if chunk_label else ""

    for side in (Handedness.Left, Handedness.Right):
        side_name = "left" if side == Handedness.Left else "right"
        ts_list: list[int] = []
        joint_angles_list: list[list[float]] = []
        wrist_mats: list[np.ndarray] = []

        for ts in chunk_ts:
            hand_frame = hand_provider.get_pose_at_timestamp(
                ts, TimeQueryOptions.CLOSEST, TimeDomain.TIME_CODE,
            )
            if hand_frame is None or side not in hand_frame.pose3d_collection.poses:
                continue
            hand_pose = hand_frame.pose3d_collection.poses[side]
            if hand_pose.wrist_pose is None:
                continue
            ts_list.append(ts)
            joint_angles_list.append(hand_pose.joint_angles)
            wrist_mats.append(hand_pose.wrist_pose.to_matrix())

        if not ts_list:
            continue

        print(f"  Skinning {side_name} hand: {len(ts_list)}/{n_ts} frames{label}...", flush=True)

        for i, ts in enumerate(ts_list):
            joint_angles = torch.tensor(joint_angles_list[i], dtype=torch.float64)
            wrist_tf = torch.from_numpy(wrist_mats[i]).double()
            if side == Handedness.Right:
                wrist_tf[:, 0] *= -1

            with torch.inference_mode():
                vw = skin_vertices(
                    hand_provider._hand_model, joint_angles, wrist_tf,
                ).cpu().numpy().astype(np.float64)

            vh = np.hstack([vw, np.ones((len(vw), 1))])
            hand_verts_cache[ts][side] = (T_cam0_world @ vh.T).T[:, :3]

            if (i + 1) % 20 == 0 or i + 1 == len(ts_list):
                print(f"    {side_name}: {i + 1}/{len(ts_list)} frames", flush=True)

    return hand_verts_cache


def build_object_verts_cache_by_uid(
    hot3d_provider: Hot3dDataProvider,
    object_meshes: dict[str, tuple[np.ndarray, np.ndarray]],
    chunk_ts: list[int],
    T_cam0_world: np.ndarray,
    chunk_label: str = "",
) -> dict[int, dict[str, np.ndarray]]:
    """Per timestamp: object_uid -> verts in cam0 frame."""
    cache: dict[int, dict[str, np.ndarray]] = {ts: {} for ts in chunk_ts}
    if not object_meshes:
        return cache

    provider = hot3d_provider.object_pose_data_provider
    label = f" ({chunk_label})" if chunk_label else ""

    for ts in chunk_ts:
        pose_dt = provider.get_pose_at_timestamp(
            ts, TimeQueryOptions.CLOSEST, TimeDomain.TIME_CODE,
        )
        if pose_dt is None:
            continue
        for uid, pose3d in pose_dt.pose3d_collection.poses.items():
            if uid not in object_meshes:
                continue
            verts_m, _faces = object_meshes[uid]
            T_wo = se3_to_matrix(pose3d.T_world_object)
            vh = np.hstack([verts_m, np.ones((len(verts_m), 1))])
            vw = (T_wo @ vh.T).T[:, :3]
            vh2 = np.hstack([vw, np.ones((len(vw), 1))])
            cache[ts][uid] = (T_cam0_world @ vh2.T).T[:, :3]

    n_nonempty = sum(1 for ts in chunk_ts if cache[ts])
    print(f"  Object verts: {n_nonempty}/{len(chunk_ts)} frames with objects{label}")
    return cache


def collect_wboit_meshes(
    task: str,
    ts: int,
    hand_verts_cache: dict,
    hand_triangles: np.ndarray | None,
    object_verts_cache: dict[int, dict[str, np.ndarray]],
    object_meshes: dict[str, tuple[np.ndarray, np.ndarray]],
    chromatic_object_uids: set[str] | None = None,
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Return (verts, faces) pairs for WBOIT raycasting for this task/frame."""
    flags = task_flags(task)
    mesh_list: list[tuple[np.ndarray, np.ndarray]] = []

    if flags["includes_hands"] and hand_triangles is not None:
        for verts in hand_verts_cache.get(ts, {}).values():
            mesh_list.append((np.asarray(verts, dtype=np.float64), hand_triangles))

    if flags["includes_objects"]:
        for uid, verts in object_verts_cache.get(ts, {}).items():
            if uid not in object_meshes:
                continue
            if chromatic_object_uids is not None and uid not in chromatic_object_uids:
                continue
            _v, faces = object_meshes[uid]
            mesh_list.append((np.asarray(verts, dtype=np.float64), faces))

    return mesh_list


# ---------------------------------------------------------------------------
# GPU offscreen renderer helpers (Filament + EGL)
# ---------------------------------------------------------------------------

def create_offscreen_renderer(width: int, height: int) -> rendering.OffscreenRenderer:
    render = rendering.OffscreenRenderer(width, height)
    render.scene.set_background([0.0, 0.0, 0.0, 1.0])
    # Depth is unaffected by lighting, but disable the sun so nothing surprising
    # happens if a lit material sneaks in.
    try:
        render.scene.scene.enable_sun_light(False)
    except Exception:
        pass
    return render


def make_point_material(point_size: float) -> rendering.MaterialRecord:
    mat = rendering.MaterialRecord()
    mat.shader = "defaultUnlit"
    mat.point_size = float(point_size)
    return mat


def make_mesh_material() -> rendering.MaterialRecord:
    mat = rendering.MaterialRecord()
    # Unlit: depth capture ignores shading, so we skip normals/lighting entirely.
    mat.shader = "defaultUnlit"
    return mat


def _refresh_mesh(render, name, mesh, verts, material):
    """Remove any existing geometry under `name`, then re-add with updated verts.

    Filament has no in-place vertex mutation for meshes, so per-frame updates go
    through remove + add.  `verts` may be None -> geometry stays removed.
    """
    if render.scene.has_geometry(name):
        render.scene.remove_geometry(name)
    if verts is None:
        return
    mesh.vertices = o3d.utility.Vector3dVector(verts)
    render.scene.add_geometry(name, mesh, material)


def _hand_geo_name(side) -> str:
    return "hand_L" if side == Handedness.Left else "hand_R"


FALLBACK_TASK = "scene_hands"
OBJECT_TASKS = frozenset({"scene_objects", "hands_objects"})


def write_render_meta(
    output_dir: str,
    stem: str,
    task: str,
    initial_task: str,
    chunk_ts: list[int],
    ref_ts: int,
    object_uids: list[str],
    object_names: list[str],
    moving_object_uids: list[str],
    static_object_uids: list[str],
    regular_object_uids: list[str],
    render_object_uids: list[str],
    paired_object_uids: list[str],
    excluded_object_uids: list[str],
    manifest_fp,
    *,
    regular_depth_only: bool = False,
    pi3_scale: float = 1.0,
    pi3_scale_info: dict | None = None,
) -> None:
    flags = task_flags(task)
    depth_video = f"{stem}_depth.mp4"
    gt_video = f"{stem}_gt.mp4"
    ref_image = f"{stem}_gt_frame0.png"
    fg_mask_npz = f"{stem}_fg_mask.npz"
    fg_mask_preview_mp4 = f"{stem}_fg_mask_preview.mp4"

    meta = {
        "task": task,
        "mode": task,
        "initial_task": initial_task,
        "stem": stem,
        "depth_video": depth_video,
        "gt_video": gt_video,
        "reference_image": ref_image,
        "fg_mask_npz": fg_mask_npz,
        "fg_mask_preview_mp4": fg_mask_preview_mp4,
        "fg_mask_semantics": FG_MASK_SEMANTICS,
        "chunk_timestamps_ns": chunk_ts,
        "first_frame_timestamp_ns": ref_ts,
        "object_uids": object_uids,
        "object_names": object_names,
        "moving_object_uids": moving_object_uids,
        "static_object_uids": static_object_uids,
        "regular_object_uids": regular_object_uids,
        "render_object_uids": render_object_uids,
        "paired_object_uids": paired_object_uids,
        "excluded_object_uids": excluded_object_uids,
        "regular_depth_only": regular_depth_only,
        "pi3_scale": pi3_scale,
        **flags,
    }
    if pi3_scale_info:
        meta["pi3_scale_info"] = pi3_scale_info
    meta_path = os.path.join(output_dir, f"{stem}_render_meta.json")
    with open(meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, indent=2)
    manifest_fp.write(json.dumps(meta) + "\n")
    manifest_fp.flush()


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("--chunks-dir", required=True,
                   help="Directory containing .npz files from pi3_infer_chunks.py")
    p.add_argument("--output-dir", default=None,
                   help="Write rendered videos/masks/meta here (default: --chunks-dir)")
    p.add_argument("--sequence-folder", required=True,
                   help="HOT3D Aria sequence folder")
    p.add_argument("--vrs", required=True, help="Path to Aria VRS file (recording.vrs)")
    p.add_argument("--task", default="paper",
                   choices=[*ALL_TASKS, "paper", "cycle"],
                   help="Control mode per chunk: 'paper' (45/45/10 split), fixed mode, "
                        "or 'cycle' for debugging")
    p.add_argument("--task-seed", type=int, default=0,
                   help="Seed for --task paper (deterministic per chunk stem)")
    p.add_argument("--camera-models", default=None,
                   help="Path to camera_models.json; defaults to "
                        "<sequence-folder>/camera_models.json")
    p.add_argument("--object-library", default=None,
                   help="HOT3D Assets folder (instance.json); auto-discovered if omitted")
    p.add_argument("--target-fps", type=float, default=30.0,
                   help="Output video FPS (default: 30)")
    p.add_argument("--point-size", type=float, default=8.0,
                   help="Open3D point radius in pixels (default: 8.0)")
    p.add_argument("--overlay-color-map", default="turbo",
                   choices=["turbo", "jet", "viridis", "magma", "inferno"],
                   help="Colormap for occluded-depth-chroma (default: turbo)")
    p.add_argument("--depth-color-range", default="percentile",
                   choices=["percentile", "fixed"],
                   help="Depth->colour normalisation for WBOIT chroma")
    p.add_argument("--depth-near", type=float, default=0.1,
                   help="Near depth (m) for --depth-color-range fixed (default: 0.1)")
    p.add_argument("--depth-far", type=float, default=0.8,
                   help="Far depth (m) for --depth-color-range fixed (default: 0.8)")
    p.add_argument("--chroma-mode", default="composite",
                   choices=["composite", "midgray", "chroma"],
                   help="How occluded-depth-chroma is blended (default: composite)")
    p.add_argument("--chroma-saturation", type=float, default=1.0,
                   help="Chroma/blend strength in [0,1] (default: 1.0)")
    p.add_argument("--chroma-alpha", type=float, default=0.85,
                   help="Per-layer WBOIT alpha in [0,1] (default: 0.85)")
    p.add_argument("--chroma-min-luma", type=int, default=0,
                   help="Minimum luminance for chroma pixels (default: 0)")
    p.add_argument("--object-motion-eps-m", type=float, default=0.02,
                   help="World-frame translation (m) above which an object counts "
                        "as chunk-moving (peeled depth in scene_objects; default: 2 cm)")
    p.add_argument("--object-motion-eps-deg", type=float, default=5.0,
                   help="World-frame rotation (deg) above which an object counts "
                        "as chunk-moving (default: 5 deg)")
    p.add_argument("--debug", action="store_true",
                   help="Write B&W fg_mask preview MP4 per chunk (QA only, not lossless)")
    p.add_argument("--regular-depth-only", action="store_true",
                   help="Open3D grayscale depth only (no WBOIT peeled/chroma overlays). "
                        "scene_objects still skips chunks with no chunk-moving objects.")
    return p.parse_args()


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    args = parse_args()
    seq = args.sequence_folder
    output_dir = os.path.abspath(args.output_dir or args.chunks_dir)
    os.makedirs(output_dir, exist_ok=True)

    if args.camera_models is None:
        args.camera_models = os.path.join(seq, "camera_models.json")

    need_hands = run_needs_hands(args.task)
    need_objects = run_needs_objects(args.task)

    if args.task == "paper":
        print("Task mode: paper (45% scene_hands, 45% scene_objects, 10% hands_objects)")
    elif args.task == "cycle":
        print("Task mode: cycle scene_hands -> scene_objects -> hands_objects")
    else:
        print(f"Task mode: {args.task} for every chunk")
    if output_dir != os.path.abspath(args.chunks_dir):
        print(f"Output dir: {output_dir}")
    if args.regular_depth_only:
        print("Depth mode: regular Open3D grayscale only (no WBOIT overlays)")

    # -- 1. Load calibration ----------------------------------------------
    print(f"Loading calibration: {args.camera_models}")
    T_device_cam_rgb, fisheye_calib, pinhole_calib, pinhole_K = (
        load_aria_rgb_calibration(args.camera_models)
    )
    RENDER_W = fisheye_calib.get_image_size()[0]
    RENDER_H = fisheye_calib.get_image_size()[1]
    print(f"  Render resolution: {RENDER_W}x{RENDER_H}")

    # -- 2. Load trajectory -----------------------------------------------
    print("Loading trajectory...")
    headset_provider = load_headset_pose_provider_from_csv(
        os.path.join(seq, "headset_trajectory.csv"),
    )
    print(f"  {len(headset_provider.timestamp_ns_list):,} poses")

    # -- 3. Open VRS ------------------------------------------------------
    print(f"Loading VRS: {args.vrs}")
    vrs_provider = aria_dp.create_vrs_data_provider(args.vrs)
    vrs_rgb_stream_id = StreamId(RGB_STREAM_ID)

    # -- 4. Load UmeTrack (required for hand tasks) -----------------------
    traj_path = os.path.join(seq, "umetrack_hand_pose_trajectory.jsonl")
    profile_path = os.path.join(seq, "umetrack_hand_user_profile.json")
    hand_provider = None
    hand_triangles = None
    hand_n_verts = 0

    if os.path.isfile(traj_path) and os.path.isfile(profile_path):
        print("Loading UmeTrack hand data...")
        hand_provider = UmeTrackHandDataProvider(traj_path, profile_path)
        model = hand_provider._hand_model
        if model is not None and model.mesh_triangles is not None and model.mesh_vertices is not None:
            hand_triangles = model.mesh_triangles.int().numpy()
            hand_n_verts = model.mesh_vertices.shape[0]
            print(f"  {hand_n_verts} vertices, {hand_triangles.shape[0]} triangles")
        else:
            hand_provider = None

    if need_hands and hand_provider is None:
        print("[ERROR] Hand tasks require UmeTrack hand data.", file=sys.stderr)
        sys.exit(1)

    # -- 5. Load HOT3D objects (required for object tasks) ----------------
    object_library_path = find_object_library(
        args.object_library, seq, str(HOT3D_TOOLKIT),
    )
    hot3d_provider = None
    object_meshes: dict[str, tuple[np.ndarray, np.ndarray]] = {}

    if need_objects:
        if not (_HOT3D_API_OK and _TRIMESH_OK):
            print("[ERROR] Object tasks require dataset_api and trimesh.", file=sys.stderr)
            sys.exit(1)
        if object_library_path is None:
            print("[ERROR] Object tasks require HOT3D Assets (instance.json). "
                  "Pass --object-library.", file=sys.stderr)
            sys.exit(1)

    if _HOT3D_API_OK and _TRIMESH_OK and object_library_path is not None:
        print(f"Loading object library: {object_library_path}")
        object_library = load_object_library(object_library_path)
        dyn_csv = os.path.join(seq, "dynamic_objects.csv")
        if os.path.isfile(dyn_csv):
            # Load dynamic objects from CSV directly (skips re-opening the VRS file)
            hot3d_provider = SimpleNamespace(
                object_library=object_library,
                object_pose_data_provider=load_pose_data_provider_from_csv(dyn_csv),
            )
        else:
            hot3d_provider = Hot3dDataProvider(
                sequence_folder=seq,
                object_library=object_library,
                fail_on_missing_data=False,
            )
        object_meshes = load_trimesh_objects(hot3d_provider)
        print(f"  {len(object_meshes)} object mesh(es) loaded")
        if need_objects and not object_meshes:
            print("[ERROR] No loadable object meshes found.", file=sys.stderr)
            sys.exit(1)

    uid_to_name = load_scene_object_map(seq)
    if hot3d_provider is not None:
        uid_to_name = {
            **uid_to_name,
            **hot3d_provider.object_library.object_id_to_name_dict,
        }
    object_uids = list(uid_to_name.keys())
    object_names = [uid_to_name[uid] for uid in object_uids]

    overlay_lut_rgb = build_colormap_lut_rgb(args.overlay_color_map)
    overlay_lut01 = overlay_lut_rgb.astype(np.float64) / 255.0

    # -- 6. Discover .npz files -------------------------------------------
    npz_files = sorted(
        f for f in glob.glob(os.path.join(args.chunks_dir, "*.npz"))
        if "_tracks_meta" not in os.path.basename(f)
        and "_fg_mask" not in os.path.basename(f)
    )
    if not npz_files:
        print(f"[ERROR] No .npz files in {args.chunks_dir}")
        sys.exit(1)
    print(f"Found {len(npz_files)} chunk .npz files\n")

    hand_hidden = make_hidden_verts(hand_n_verts)
    object_hidden: dict[str, np.ndarray] = {
        uid: make_hidden_verts(len(object_meshes[uid][0]))
        for uid in object_meshes
    }

    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    manifest_path = os.path.join(output_dir, "render_v2_manifest.jsonl")

    # -- 7. Pass 1: load chunks + pre-compute caches ----------------------
    print(f"Pass 1 - loading {len(npz_files)} chunks...\n")
    t_total = time.time()
    chunk_records: list[dict | None] = []

    for chunk_idx, npz_path in enumerate(npz_files):
        basename = os.path.splitext(os.path.basename(npz_path))[0]
        chunk_task = assign_task_for_chunk(
            chunk_idx, basename, args.task, task_seed=args.task_seed,
        )
        print(f"-- {basename}  task={chunk_task} --")

        data = np.load(npz_path)
        local_points_hw = data["local_points"].astype(np.float64)
        mask_hw = data["mask"].astype(bool)
        if "scale_mask" in data:
            scale_mask_hw = data["scale_mask"].astype(bool)
        else:
            scale_mask_hw = mask_hw.copy()
        image_hw = data["image"].clip(0.0, 1.0)

        render_K = (
            data["aria_pinhole_K"].astype(np.float64)
            if "aria_pinhole_K" in data else pinhole_K
        )
        chunk_ts = data["chunk_timestamps_ns"].tolist()
        ref_ts = int(data["first_frame_timestamp_ns"])

        ref_pose = headset_provider.get_pose_at_timestamp(
            ref_ts, TimeQueryOptions.CLOSEST, TimeDomain.TIME_CODE,
        )
        if ref_pose is None:
            print(f"  [WARN] No pose at ref_ts={ref_ts}; skipping")
            chunk_records.append(None)
            continue

        T_world_device_0 = se3_to_matrix(ref_pose.pose3d.T_world_device)
        T_world_cam0 = T_world_device_0 @ T_device_cam_rgb
        T_cam0_world = np.linalg.inv(T_world_cam0)

        hand_verts_cache: dict = {}
        if hand_provider is not None:
            hand_verts_cache = build_hand_verts_cache(
                hand_provider, chunk_ts, T_cam0_world, chunk_label=basename,
            )

        object_verts_cache: dict[int, dict[str, np.ndarray]] = {}
        if hot3d_provider is not None:
            obj_ts = chunk_ts if chunk_task in OBJECT_TASKS else [ref_ts]
            object_verts_cache = build_object_verts_cache_by_uid(
                hot3d_provider, object_meshes, obj_ts, T_cam0_world,
                chunk_label=basename,
            )

        ref_vertices: list[np.ndarray] = []
        ref_vertices.extend(hand_verts_cache.get(ref_ts, {}).values())
        ref_vertices.extend(object_verts_cache.get(ref_ts, {}).values())
        pi3_scale, pi3_scale_info = estimate_pi3_scale(
            local_points_hw,
            scale_mask_hw,
            ref_vertices,
            render_K,
            RENDER_W,
            RENDER_H,
        )
        if pi3_scale != 1.0:
            print(
                f"  Pi3 scale: {pi3_scale:.4f} ({pi3_scale_info.get('reason')}, "
                f"samples={pi3_scale_info.get('samples', 0)})"
            )
        local_points_hw = local_points_hw * pi3_scale
        local_pts = local_points_hw.reshape(-1, 3)
        mask = mask_hw.reshape(-1)
        image = image_hw.reshape(-1, 3)
        pts_valid = local_pts[mask]
        rgb_valid = image[mask]
        print(f"  {len(chunk_ts)} frames, {pts_valid.shape[0]:,} valid points")

        initial_task = chunk_task
        moving_object_uids: set[str] = set()
        static_object_uids: set[str] = set()

        if hot3d_provider is not None:
            moving_object_uids, static_object_uids = classify_moving_object_uids(
                hot3d_provider.object_pose_data_provider, chunk_ts,
                eps_trans_m=args.object_motion_eps_m,
                eps_rot_deg=args.object_motion_eps_deg,
            )
            if moving_object_uids or static_object_uids:
                def _name(uid: str) -> str:
                    return uid_to_name.get(uid, uid)
                if moving_object_uids:
                    print(f"  Chunk-moving objects (peeled depth): "
                          f"{', '.join(_name(u) for u in sorted(moving_object_uids))}")
                if static_object_uids:
                    print(f"  Static objects (regular depth): "
                          f"{', '.join(_name(u) for u in sorted(static_object_uids))}")

            if not moving_object_uids and initial_task == "hands_objects":
                print(f"  No moving objects -> fallback {FALLBACK_TASK} "
                      f"(was {initial_task})")
                chunk_task = FALLBACK_TASK
                object_verts_cache = {}
            elif initial_task == "scene_objects" and not moving_object_uids:
                print("  No chunk-moving objects -> skipping")
                chunk_records.append(None)
                continue

        render_object_uids: set[str] = set()
        regular_object_uids: set[str] = set()
        chromatic_object_uids: set[str] = set()
        paired_object_uids: set[str] = set()
        excluded_object_uids: set[str] = set()

        if chunk_task in OBJECT_TASKS and object_verts_cache:
            present = present_object_uids(object_verts_cache, chunk_ts)
            (
                regular_object_uids,
                chromatic_object_uids,
                paired_object_uids,
                excluded_object_uids,
            ) = resolve_object_render_sets(
                chunk_task, moving_object_uids, static_object_uids,
                uid_to_name, present,
            )
            render_object_uids = regular_object_uids | chromatic_object_uids

            def _oname(uid: str) -> str:
                return uid_to_name.get(uid, uid)

            if chunk_task == "scene_objects":
                if regular_object_uids:
                    print(f"  Open3D (regular depth): "
                          f"{', '.join(_oname(u) for u in sorted(regular_object_uids))}")
                if chromatic_object_uids:
                    print(f"  WBOIT (peeled depth): "
                          f"{', '.join(_oname(u) for u in sorted(chromatic_object_uids))}")
            elif chunk_task == "hands_objects":
                if render_object_uids:
                    print(f"  Render objects: "
                          f"{', '.join(_oname(u) for u in sorted(render_object_uids))}")
                if paired_object_uids:
                    print(f"  Paired containers (chroma): "
                          f"{', '.join(_oname(u) for u in sorted(paired_object_uids))}")
                if excluded_object_uids:
                    print(f"  Excluded static: "
                          f"{', '.join(_oname(u) for u in sorted(excluded_object_uids))}")

        chunk_records.append({
            "basename": basename,
            "task": chunk_task,
            "initial_task": initial_task,
            "pts_valid": pts_valid,
            "rgb_valid": rgb_valid,
            "render_K": render_K,
            "chunk_ts": chunk_ts,
            "ref_ts": ref_ts,
            "T_world_cam0": T_world_cam0,
            "T_cam0_world": T_cam0_world,
            "hand_verts_cache": hand_verts_cache,
            "object_verts_cache": object_verts_cache,
            "moving_object_uids": moving_object_uids,
            "static_object_uids": static_object_uids,
            "regular_object_uids": regular_object_uids,
            "render_object_uids": render_object_uids,
            "chromatic_object_uids": chromatic_object_uids,
            "paired_object_uids": paired_object_uids,
            "excluded_object_uids": excluded_object_uids,
            "pi3_scale": pi3_scale,
            "pi3_scale_info": pi3_scale_info,
        })

    # -- 8. Create ONE GPU offscreen renderer -----------------------------
    print("\nInitialising GPU offscreen renderer (Filament + EGL)...", flush=True)
    render = create_offscreen_renderer(RENDER_W, RENDER_H)
    pcd_material = make_point_material(args.point_size)
    mesh_material = make_mesh_material()

    # Persistent mesh objects; we swap their vertex buffers per frame and
    # remove+add them into the Filament scene (no in-place vertex mutation).
    hand_meshes_o3d: dict = {}
    if hand_provider is not None and hand_triangles is not None:
        for side in (Handedness.Left, Handedness.Right):
            m = o3d.geometry.TriangleMesh()
            m.vertices = o3d.utility.Vector3dVector(hand_hidden.copy())
            m.triangles = o3d.utility.Vector3iVector(hand_triangles)
            hand_meshes_o3d[side] = m

    object_meshes_o3d: dict[str, o3d.geometry.TriangleMesh] = {}
    for uid, (_verts, faces) in object_meshes.items():
        m = o3d.geometry.TriangleMesh()
        m.vertices = o3d.utility.Vector3dVector(object_hidden[uid].copy())
        m.triangles = o3d.utility.Vector3iVector(faces)
        object_meshes_o3d[uid] = m

    # -- 9. Pass 2: render each chunk (one task per chunk) ----------------
    print(f"\nPass 2 - rendering {len(chunk_records)} chunks (one task each)...\n")

    with open(manifest_path, "a", encoding="utf-8") as manifest_fp:
        for rec in chunk_records:
            if rec is None:
                continue

            basename = rec["basename"]
            task = rec["task"]
            flags = task_flags(task)
            pts_valid = rec["pts_valid"]
            rgb_valid = rec["rgb_valid"]
            render_K = rec["render_K"]
            chunk_ts = rec["chunk_ts"]
            ref_ts = rec["ref_ts"]
            T_world_cam0 = rec["T_world_cam0"]
            hand_verts_cache = rec["hand_verts_cache"]
            object_verts_cache = rec["object_verts_cache"]
            regular_object_uids = rec["regular_object_uids"]
            render_object_uids = rec["render_object_uids"]
            if args.regular_depth_only:
                open3d_object_uids = (
                    render_object_uids if flags["includes_objects"] else set()
                )
                fg_mask_object_uids = (
                    render_object_uids if flags["includes_objects"] else None
                )
            else:
                open3d_object_uids = (
                    regular_object_uids if task == "scene_objects"
                    else render_object_uids
                )
                fg_mask_object_uids = (
                    rec["chromatic_object_uids"] if flags["includes_objects"] else None
                )

            t0 = time.time()
            t_depth_accum = 0.0
            t_wboit_accum = 0.0
            print(f"-- {basename}  task={task} --")

            pcd = o3d.geometry.PointCloud()
            pcd.points = o3d.utility.Vector3dVector(pts_valid)
            pcd.colors = o3d.utility.Vector3dVector(rgb_valid)

            gt_path = os.path.join(output_dir, f"{basename}_gt.mp4")
            gt_frame0_path = os.path.join(output_dir, f"{basename}_gt_frame0.png")
            gt_writer = cv2.VideoWriter(
                gt_path, fourcc, args.target_fps, (RENDER_W, RENDER_H),
            )
            gt_frame0_saved = False

            intrinsic = o3d.camera.PinholeCameraIntrinsic(
                RENDER_W, RENDER_H,
                render_K[0, 0], render_K[1, 1], render_K[0, 2], render_K[1, 2],
            )

            depth_path = os.path.join(output_dir, f"{basename}_depth.mp4")
            depth_writer = cv2.VideoWriter(
                depth_path, fourcc, args.target_fps, (RENDER_W, RENDER_H),
            )
            fg_mask_frames: list[np.ndarray] = []

            # Reset the scene for this chunk.  The point cloud is static within a
            # chunk (camera moves, geometry doesn't), so add it once here.
            render.scene.clear_geometry()
            if flags["includes_scene"]:
                render.scene.add_geometry("pcd", pcd, pcd_material)

            dpi_warned = False

            for i, ts in enumerate(chunk_ts):
                pose_dt = headset_provider.get_pose_at_timestamp(
                    ts, TimeQueryOptions.CLOSEST, TimeDomain.TIME_CODE,
                )
                if pose_dt is None:
                    print(f"  [WARN] No pose at ts={ts}; skipping frame {i}")
                    continue

                T_wd = se3_to_matrix(pose_dt.pose3d.T_world_device)
                T_wc = T_wd @ T_device_cam_rgb
                T_cam_t_cam0 = np.linalg.inv(T_wc) @ T_world_cam0

                # Per-frame moving geometry: remove stale, add present.
                if flags["includes_hands"]:
                    overlay_entry = hand_verts_cache.get(ts, {})
                    for side, m in hand_meshes_o3d.items():
                        _refresh_mesh(
                            render, _hand_geo_name(side), m,
                            overlay_entry.get(side), mesh_material,
                        )

                if flags["includes_objects"]:
                    obj_entry = object_verts_cache.get(ts, {})
                    for uid, m in object_meshes_o3d.items():
                        if uid not in open3d_object_uids:
                            continue
                        _refresh_mesh(
                            render, f"obj_{uid}", m,
                            obj_entry.get(uid), mesh_material,
                        )

                # Camera: same 3x3 K and 4x4 world->camera extrinsic as before.
                render.setup_camera(intrinsic, T_cam_t_cam0)

                # GPU depth capture.  z_in_view_space=True -> metric view-space Z
                # in meters, background = inf (Open3D >= 0.16).
                _t = time.time()
                depth_img = render.render_to_depth_image(z_in_view_space=True)
                depth_np = np.asarray(depth_img)
                t_depth_accum += time.time() - _t

                buf_h, buf_w = depth_np.shape[:2]
                if buf_w != RENDER_W or buf_h != RENDER_H:
                    if not dpi_warned:
                        print(f"  [WARN] Depth buffer {buf_w}x{buf_h} != "
                              f"{RENDER_W}x{RENDER_H} - resizing")
                        dpi_warned = True
                    depth_np = cv2.resize(
                        depth_np, (RENDER_W, RENDER_H),
                        interpolation=cv2.INTER_NEAREST,
                    )

                frame_rgb = depth_to_rgb_frame(depth_np)

                if args.depth_color_range == "fixed":
                    lo, hi = args.depth_near, args.depth_far
                else:
                    rng = depth_percentile_range(depth_np)
                    lo, hi = rng if rng is not None else (args.depth_near, args.depth_far)

                # -- WBOIT occluded-depth-chroma (CPU / Embree; GPU port does
                #    NOT touch this path) --
                wboit_meshes = collect_wboit_meshes(
                    task, ts, hand_verts_cache, hand_triangles,
                    object_verts_cache, object_meshes,
                    chromatic_object_uids=fg_mask_object_uids,
                )
                scene, origins, dirs, fg_mask_u8 = prepare_fg_raycast(
                    wboit_meshes, render_K, T_cam_t_cam0, RENDER_W, RENDER_H,
                )
                fg_mask_frames.append(fg_mask_u8)
                if not args.regular_depth_only and scene is not None:
                    _t = time.time()
                    R2 = T_cam_t_cam0[2, :3]
                    tz = T_cam_t_cam0[2, 3]
                    color01, coverage = wboit_occluded_meshes(
                        scene, origins, dirs, R2, tz,
                        overlay_lut01, lo, hi, args.chroma_alpha,
                        color_front_layer=(task == "scene_objects"),
                    )
                    frame_rgb = inject_occluded_chroma(
                        frame_rgb, color01, coverage,
                        args.chroma_saturation, args.chroma_mode,
                        args.chroma_min_luma,
                    )
                    t_wboit_accum += time.time() - _t

                depth_writer.write(cv2.cvtColor(frame_rgb, cv2.COLOR_RGB2BGR))

                vrs_img = vrs_provider.get_image_data_by_time_ns(
                    vrs_rgb_stream_id, ts, TimeDomain.TIME_CODE,
                    TimeQueryOptions.CLOSEST,
                )
                frame_fish = vrs_img[0].to_numpy_array()
                if frame_fish.ndim == 2:
                    frame_fish = cv2.cvtColor(frame_fish, cv2.COLOR_GRAY2RGB)
                frame_undist = distort_by_calibration(
                    frame_fish, pinhole_calib, fisheye_calib,
                )
                if frame_undist.shape[:2] != (RENDER_H, RENDER_W):
                    frame_undist = cv2.resize(
                        frame_undist, (RENDER_W, RENDER_H),
                        interpolation=cv2.INTER_AREA,
                    )
                gt_bgr = cv2.cvtColor(frame_undist, cv2.COLOR_RGB2BGR)
                gt_writer.write(gt_bgr)
                if not gt_frame0_saved:
                    cv2.imwrite(gt_frame0_path, gt_bgr)
                    gt_frame0_saved = True

            depth_writer.release()
            gt_writer.release()

            fg_mask_path = os.path.join(output_dir, f"{basename}_fg_mask.npz")
            if fg_mask_frames:
                save_fg_mask_npz(fg_mask_path, fg_mask_frames)
                print(f"  fg_mask: {len(fg_mask_frames)} frames -> "
                      f"{os.path.basename(fg_mask_path)}")
            if args.debug and fg_mask_frames:
                preview_path = os.path.join(
                    output_dir, f"{basename}_fg_mask_preview.mp4",
                )
                write_fg_mask_preview_mp4(
                    preview_path, np.stack(fg_mask_frames, axis=0), args.target_fps,
                )
                print(f"  fg_mask preview -> {os.path.basename(preview_path)}")

            write_render_meta(
                output_dir, basename, task, rec["initial_task"],
                chunk_ts, ref_ts, object_uids, object_names,
                sorted(rec["moving_object_uids"]),
                sorted(rec["static_object_uids"]),
                sorted(rec["regular_object_uids"]),
                sorted(rec["render_object_uids"]),
                sorted(rec["paired_object_uids"]),
                sorted(rec["excluded_object_uids"]),
                manifest_fp,
                regular_depth_only=args.regular_depth_only,
                pi3_scale=rec.get("pi3_scale", 1.0),
                pi3_scale_info=rec.get("pi3_scale_info"),
            )

            elapsed = time.time() - t0
            print(f"  -> {os.path.basename(depth_path)}  "
                  f"({elapsed:.1f}s | depth {t_depth_accum:.1f}s, "
                  f"wboit {t_wboit_accum:.1f}s)")

    total = time.time() - t_total
    print(f"\nDone. {len(npz_files)} chunks in {total:.1f}s")
    print(f"Manifest: {manifest_path}")


if __name__ == "__main__":
    main()
