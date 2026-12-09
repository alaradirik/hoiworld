"""Align Pi3 scene depth to metric HOT3D geometry."""

from __future__ import annotations

import numpy as np


def estimate_pi3_scale(
    local_points: np.ndarray,
    valid_mask: np.ndarray,
    reference_vertices: list[np.ndarray],
    intrinsic_native: np.ndarray,
    native_width: int,
    native_height: int,
    *,
    min_samples: int = 50,
) -> tuple[float, dict]:
    if not reference_vertices:
        return 1.0, {"reason": "no_reference_geometry", "samples": 0}
    vertices = np.concatenate(reference_vertices, axis=0)
    output_height, output_width = valid_mask.shape
    depth = vertices[:, 2]
    valid_depth = np.isfinite(depth) & (depth > 0.05) & (depth < 3.0)
    u = intrinsic_native[0, 0] * vertices[:, 0] / np.maximum(depth, 1e-8)
    u += intrinsic_native[0, 2]
    v = intrinsic_native[1, 1] * vertices[:, 1] / np.maximum(depth, 1e-8)
    v += intrinsic_native[1, 2]
    ui = np.rint(u * output_width / native_width).astype(int)
    vi = np.rint(v * output_height / native_height).astype(int)
    inside = (
        valid_depth
        & (ui >= 0)
        & (ui < output_width)
        & (vi >= 0)
        & (vi < output_height)
    )
    # Front-surface z-buffer per pixel so back-facing / occluded mesh vertices
    # do not bias the depth ratio upward against visible geometry.
    zbuf = np.full((output_height, output_width), np.inf, dtype=np.float64)
    np.minimum.at(zbuf, (vi[inside], ui[inside]), depth[inside])
    pi3_depth = local_points[..., 2]
    usable = (
        np.isfinite(zbuf)
        & valid_mask
        & np.isfinite(pi3_depth)
        & (pi3_depth > 1e-6)
    )
    count = int(usable.sum())
    if count < min_samples:
        return 1.0, {"reason": "insufficient_reference_pixels", "samples": count}
    ratios = zbuf[usable] / pi3_depth[usable]
    ratios = ratios[np.isfinite(ratios) & (ratios > 0)]
    if len(ratios) < min_samples:
        return 1.0, {"reason": "insufficient_depth_ratios", "samples": len(ratios)}
    scale = float(np.median(ratios))
    residual = float(
        np.median(np.abs(pi3_depth[usable] * scale - zbuf[usable]))
    )
    return scale, {
        "reason": "gt_geometry",
        "samples": int(len(ratios)),
        "median_abs_depth_error_m": residual,
    }