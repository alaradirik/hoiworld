"""
Shared utilities for render_depth_chunks*.py.

Sections:
  - Foreground mesh masks (raycast, NPZ/MP4 export)
  - Object motion classification and per-task render sets
  - Object library loading and scene_objects GT sidecar export
"""

from __future__ import annotations

import hashlib
import json
import os

import cv2
import numpy as np
import open3d as o3d
from projectaria_tools.core.sensor_data import TimeDomain, TimeQueryOptions
from projectaria_tools.core.sophus import SE3

from data_loaders.loader_object_library import ObjectLibrary

try:
    import trimesh

    _TRIMESH_OK = True
except ImportError:
    _TRIMESH_OK = False

try:
    from dataset_api import Hot3dDataProvider

    _HOT3D_API_OK = True
except ImportError:
    Hot3dDataProvider = object  # type: ignore
    _HOT3D_API_OK = False

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

FG_MASK_SEMANTICS = "uint8 0=background 1=foreground_mesh"
MASK_SEMANTICS = "uint8 0=background 1=object_mesh_silhouette"

# Match utils/export_depth_control_dataset.py
TARGET_FRAMES = 49
OUT_W, OUT_H = 832, 480

UTENSIL_INSTANCE_NAMES = frozenset({
    "spoon_wooden",
    "spatula_red",
    "potato_masher",
})
CONTAINER_INSTANCE_NAMES = frozenset({
    "bowl",
    "plate_bamboo",
})

_ROT90CW_K = np.array([
    [0.0, 1.0, 0.0],
    [-1.0, 0.0, 0.0],
    [0.0, 0.0, 1.0],
], dtype=np.float64)


# ---------------------------------------------------------------------------
# Geometry
# ---------------------------------------------------------------------------

def se3_to_matrix(pose: SE3) -> np.ndarray:
    mat = np.eye(4, dtype=np.float64)
    mat[:3, :3] = pose.rotation().to_matrix()
    mat[:3, 3] = pose.translation()
    return mat


def rotation_delta_deg(R0: np.ndarray, R1: np.ndarray) -> float:
    """Geodesic angle (deg) between two rotation matrices."""
    R_rel = R0.T @ R1
    cos = np.clip((np.trace(R_rel) - 1.0) * 0.5, -1.0, 1.0)
    return float(np.degrees(np.arccos(cos)))


def rotate_intrinsic_cw90(K: np.ndarray) -> np.ndarray:
    """Intrinsic after 90° CW image rotation."""
    return _ROT90CW_K @ K


# ---------------------------------------------------------------------------
# Foreground mesh masks
# ---------------------------------------------------------------------------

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


def foreground_hit_mask(scene, origins: np.ndarray, dirs: np.ndarray) -> np.ndarray:
    """First-hit boolean mask (H, W) against a RaycastingScene."""
    H, W = origins.shape[:2]
    N = H * W
    o = np.ascontiguousarray(origins.reshape(N, 3).astype(np.float32))
    d = np.ascontiguousarray(dirs.reshape(N, 3).astype(np.float32))
    rays = o3d.core.Tensor(np.ascontiguousarray(np.concatenate([o, d], axis=-1)))
    t = scene.cast_rays(rays)["t_hit"].numpy()
    return np.isfinite(t).reshape(H, W)


def prepare_fg_raycast(
    wboit_meshes: list[tuple[np.ndarray, np.ndarray]],
    K,
    extrinsic,
    width: int,
    height: int,
):
    """
    Build raycast scene for foreground meshes.  Returns (scene, origins, dirs, fg_u8).
    When mesh_list is empty, scene/origins/dirs are None and fg_u8 is all zeros.
    """
    if not wboit_meshes:
        return None, None, None, np.zeros((height, width), dtype=np.uint8)

    scene = build_raycasting_scene(wboit_meshes)
    origins, dirs = make_pinhole_rays(K, extrinsic, width, height)
    fg_u8 = foreground_hit_mask(scene, origins, dirs).astype(np.uint8)
    return scene, origins, dirs, fg_u8


def save_fg_mask_npz(path: str, frames: list[np.ndarray]) -> None:
    """Save (T, H, W) uint8 foreground masks losslessly."""
    if not frames:
        return
    stacked = np.stack(frames, axis=0).astype(np.uint8)
    np.savez_compressed(
        path,
        fg_mask=stacked,
        fg_mask_semantics=FG_MASK_SEMANTICS,
    )


def write_fg_mask_preview_mp4(path: str, fg_mask: np.ndarray, fps: float) -> None:
    """
    B&W preview: white = foreground, black = background.
    Lossy mp4v — for visual QA only, not training.
    """
    if fg_mask.ndim == 2:
        frames = fg_mask[np.newaxis, ...]
    elif fg_mask.ndim == 3:
        frames = fg_mask
    else:
        raise ValueError(f"fg_mask must be 2D or 3D, got shape {fg_mask.shape}")

    t, h, w = frames.shape
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (w, h))
    if not writer.isOpened():
        raise RuntimeError(f"Cannot open VideoWriter for mask preview: {path}")
    try:
        for i in range(t):
            gray = (frames[i] > 0).astype(np.uint8) * 255
            bgr = cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)
            writer.write(bgr)
    finally:
        writer.release()


# ---------------------------------------------------------------------------
# Object motion and per-task render sets
# ---------------------------------------------------------------------------

def _object_pose_provider(provider_or_hot3d):
    if hasattr(provider_or_hot3d, "object_pose_data_provider"):
        return provider_or_hot3d.object_pose_data_provider
    return provider_or_hot3d


def classify_moving_object_uids(
    provider_or_hot3d,
    chunk_ts: list[int],
    *,
    eps_trans_m: float = 0.002,
    eps_rot_deg: float = 0.5,
    se3_to_mat=se3_to_matrix,
) -> tuple[set[str], set[str]]:
    """
    Split posed objects into moving vs static over the chunk (world frame).

    Motion is measured in world coordinates, independent of camera motion.  An
    object is moving if its pose drifts more than eps_trans_m (max displacement
    from the first pose) or eps_rot_deg (max rotation from the first pose) at
    any time during the chunk.
    """
    provider = _object_pose_provider(provider_or_hot3d)
    seen_uids: set[str] = set()
    for ts in chunk_ts:
        pose_dt = provider.get_pose_at_timestamp(
            ts, TimeQueryOptions.CLOSEST, TimeDomain.TIME_CODE,
        )
        if pose_dt is None:
            continue
        seen_uids.update(pose_dt.pose3d_collection.poses.keys())

    moving: set[str] = set()
    static: set[str] = set()
    for uid in seen_uids:
        translations: list[np.ndarray] = []
        rotations: list[np.ndarray] = []
        for ts in chunk_ts:
            pose_dt = provider.get_pose_at_timestamp(
                ts, TimeQueryOptions.CLOSEST, TimeDomain.TIME_CODE,
            )
            if pose_dt is None or uid not in pose_dt.pose3d_collection.poses:
                continue
            T = se3_to_mat(pose_dt.pose3d_collection.poses[uid].T_world_object)
            translations.append(T[:3, 3])
            rotations.append(T[:3, :3])

        if len(translations) < 2:
            static.add(uid)
            continue

        t0 = translations[0]
        max_trans = max(float(np.linalg.norm(t - t0)) for t in translations)
        R0 = rotations[0]
        max_rot = max(rotation_delta_deg(R0, R) for R in rotations[1:])

        if max_trans > eps_trans_m or max_rot > eps_rot_deg:
            moving.add(uid)
        else:
            static.add(uid)

    return moving, static


def present_object_uids(
    object_verts_cache: dict[int, dict[str, np.ndarray]],
    chunk_ts: list[int],
) -> set[str]:
    uids: set[str] = set()
    for ts in chunk_ts:
        uids.update(object_verts_cache.get(ts, {}).keys())
    return uids


def paired_container_uids(
    moving_uids: set[str],
    uid_to_name: dict[str, str],
    present_uids: set[str],
) -> set[str]:
    """Static bowls/plates co-rendered when a kitchen utensil moves (hands_objects)."""
    has_moving_utensil = any(
        uid_to_name.get(uid, "") in UTENSIL_INSTANCE_NAMES for uid in moving_uids
    )
    if not has_moving_utensil:
        return set()
    return {
        uid for uid in present_uids
        if uid_to_name.get(uid, "") in CONTAINER_INSTANCE_NAMES
    }


def resolve_object_render_sets(
    task: str,
    moving_uids: set[str],
    static_uids: set[str],
    uid_to_name: dict[str, str],
    present_uids: set[str],
) -> tuple[set[str], set[str], set[str], set[str]]:
    """
    Returns (regular_uids, chromatic_uids, paired_uids, excluded_uids).

    scene_objects:
      - regular_uids: static objects -> Open3D grayscale depth only
      - chromatic_uids: chunk-moving objects -> peeled depth (WBOIT)

    hands_objects:
      - chromatic_uids: moving objects + paired containers when applicable
      - excluded_uids: static objects omitted except paired containers
    """
    del static_uids  # static vs moving is encoded via present - moving

    if task == "scene_objects":
        chromatic = moving_uids & present_uids
        regular = present_uids - chromatic
        return regular, chromatic, set(), set()

    if task == "hands_objects":
        paired = paired_container_uids(moving_uids, uid_to_name, present_uids)
        chromatic = (moving_uids | paired) & present_uids
        excluded = present_uids - chromatic
        return set(), chromatic, paired, excluded

    return set(), set(), set(), set()


def select_manipulated_object_uid(
    chunk_ts: list[int],
    uid_to_name: dict[str, str],
    object_pose_provider,
    eps_trans_m: float,
    eps_rot_deg: float,
) -> tuple[str | None, str, dict[str, float]]:
    """
    Pick the manipulated object from GT world-frame object motion.

    Returns (uid | None, source_str, stats).
    """
    if object_pose_provider is None or not uid_to_name:
        return None, "none", {}

    trans_by_uid: dict[str, list[np.ndarray]] = {uid: [] for uid in uid_to_name}
    rot_by_uid: dict[str, list[np.ndarray]] = {uid: [] for uid in uid_to_name}
    for ts in chunk_ts:
        pose_dt = object_pose_provider.get_pose_at_timestamp(
            ts, TimeQueryOptions.CLOSEST, TimeDomain.TIME_CODE,
        )
        if pose_dt is None:
            continue
        for uid in uid_to_name:
            pose3d = pose_dt.pose3d_collection.poses.get(uid)
            if pose3d is None:
                continue
            T = se3_to_matrix(pose3d.T_world_object)
            trans_by_uid[uid].append(T[:3, 3])
            rot_by_uid[uid].append(T[:3, :3])

    best_uid: str | None = None
    best_key = (-1.0, -1.0)
    for uid in uid_to_name:
        translations = trans_by_uid[uid]
        rotations = rot_by_uid[uid]
        if len(translations) < 2:
            continue
        t0 = translations[0]
        max_disp = max(float(np.linalg.norm(t - t0)) for t in translations)
        max_rot = max(rotation_delta_deg(rotations[0], R) for R in rotations[1:])
        if max_disp <= eps_trans_m and max_rot <= eps_rot_deg:
            continue
        path_len = sum(
            float(np.linalg.norm(translations[i] - translations[i - 1]))
            for i in range(1, len(translations))
        )
        key = (path_len, max_rot)
        if key > best_key:
            best_key = key
            best_uid = uid

    if best_uid is None:
        return None, "none", {}
    stats = {"path_length_m": best_key[0], "max_rotation_deg": best_key[1]}
    return best_uid, f"motion:{uid_to_name[best_uid]}", stats


# ---------------------------------------------------------------------------
# Object library loading
# ---------------------------------------------------------------------------

def load_scene_object_map(sequence_folder: str) -> dict[str, str]:
    """Return object_uid -> instance_name from sequence metadata.json."""
    meta_path = os.path.join(sequence_folder, "metadata.json")
    if not os.path.isfile(meta_path):
        return {}
    with open(meta_path, encoding="utf-8") as f:
        meta = json.load(f)
    uids = meta.get("object_uids", [])
    names = meta.get("object_names", [])
    return dict(zip(uids, names))


def find_object_library(
    explicit: str | None,
    sequence_folder: str,
    script_dir: str,
) -> str | None:
    """Return Assets folder containing instance.json, or None."""
    candidates: list[str] = []
    if explicit:
        candidates.append(explicit)
    seq_abs = os.path.abspath(sequence_folder)
    candidates.extend([
        os.path.join(seq_abs, "assets"),
        os.path.join(os.path.dirname(seq_abs), "assets"),
        os.path.join(script_dir, "assets"),
        os.path.join(script_dir, "dataset", "assets"),
    ])
    seen: set[str] = set()
    for path in candidates:
        norm = os.path.normpath(path)
        if norm in seen:
            continue
        seen.add(norm)
        if os.path.isfile(os.path.join(norm, "instance.json")):
            return norm
    return None


def _apply_trimesh_numpy2_compat() -> None:
    if not _TRIMESH_OK:
        return
    if hasattr(np.ndarray, "ptp"):
        return

    import trimesh.base as trimesh_base
    from trimesh.constants import log, tol

    cls = trimesh_base.Trimesh

    def _vertex_normals_set(self, values):
        if values is None:
            return
        values = np.asanyarray(values, order="C", dtype=np.float64)
        if values.shape != self.vertices.shape:
            return
        if len(values) == 0 or float(np.ptp(values)) < tol.merge:
            log.debug("vertex_normals are all zero!")
            return
        self._cache["vertex_normals"] = values

    def _face_normals_set(self, values):
        if values is None:
            return
        values = np.asanyarray(values, order="C", dtype=np.float64)
        if len(values) == 0 or values.shape != self.faces.shape:
            log.debug("face_normals incorrect shape, ignoring!")
            return
        ptp = float(np.ptp(values))
        if not np.isfinite(ptp):
            log.debug("face_normals contain NaN, ignoring!")
            return
        if ptp < tol.merge:
            log.debug("face_normals all zero, ignoring!")
            return
        self._cache["face_normals"] = values

    vn = cls.vertex_normals
    fn = cls.face_normals
    cls.vertex_normals = property(vn.fget, _vertex_normals_set, vn.fdel, vn.__doc__)
    cls.face_normals = property(fn.fget, _face_normals_set, fn.fdel, fn.__doc__)


if _TRIMESH_OK:
    _apply_trimesh_numpy2_compat()


def _glb_to_trimesh(cad_path: str):
    _apply_trimesh_numpy2_compat()
    loaded = trimesh.load_mesh(
        cad_path, process=False, merge_primitives=True, file_type="glb",
    )
    if isinstance(loaded, trimesh.Trimesh):
        return loaded
    if isinstance(loaded, trimesh.Scene):
        if hasattr(loaded, "to_mesh"):
            return loaded.to_mesh()
        return loaded.dump(concatenate=True)
    raise TypeError(f"Unexpected trimesh.load_mesh result: {type(loaded)}")


def load_trimesh_objects(
    hot3d_provider: Hot3dDataProvider,
) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """object_uid -> (vertices, faces) in model space."""
    meshes: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    if not _TRIMESH_OK:
        return meshes
    lib_path = hot3d_provider.object_library.asset_folder_name
    for uid in hot3d_provider.object_pose_data_provider.object_uids_with_poses:
        cad_path = ObjectLibrary.get_cad_asset_path(
            object_library_folderpath=lib_path, object_id=uid,
        )
        if not os.path.isfile(cad_path):
            continue
        mesh = _glb_to_trimesh(cad_path)
        meshes[uid] = (
            np.asarray(mesh.vertices, dtype=np.float64),
            np.asarray(mesh.faces, dtype=np.int32),
        )
    return meshes


def resolve_cad_glb_path(object_library_path: str, uid: str) -> str:
    return os.path.abspath(
        ObjectLibrary.get_cad_asset_path(object_library_path, uid),
    )
