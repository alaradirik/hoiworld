"""Aria RGB calibration helpers shared by Pi3 inference and the compiler."""

from __future__ import annotations

import json

import numpy as np


def load_aria_rgb_calibration(camera_models_path: str):
    from projectaria_tools.core.calibration import (
        CameraCalibration,
        FISHEYE624,
        get_linear_camera_calibration,
    )
    from projectaria_tools.core.sophus import SE3

    with open(camera_models_path, encoding="utf-8") as f:
        cameras = json.load(f)
    rgb = next(c for c in cameras if c["label"] == "camera-rgb")

    quat_wxyz = rgb["T_Device_Camera"]["quaternion_wxyz"]
    trans = rgb["T_Device_Camera"]["translation_xyz"]
    T_device_camera_se3 = SE3.from_quat_and_translation(
        float(quat_wxyz[0]),
        np.array(quat_wxyz[1:], dtype=np.float64),
        np.array(trans, dtype=np.float64),
    )[0]

    T_device_camera = np.eye(4, dtype=np.float64)
    T_device_camera[:3, :3] = T_device_camera_se3.rotation().to_matrix()
    T_device_camera[:3, 3] = T_device_camera_se3.translation()

    W, H = rgb["imageWidth"], rgb["imageHeight"]
    projection_params = np.array(rgb["projectionParams"], dtype=np.float64)

    fisheye_calib = CameraCalibration(
        "camera-rgb",
        FISHEYE624,
        projection_params,
        T_device_camera_se3,
        W,
        H,
        min(W, H) / 2.0,
        rgb.get("maxSolidAngle", 1.0),
        rgb.get("serialNumber", ""),
    )

    focal_length = float(projection_params[0])
    pinhole_calib = get_linear_camera_calibration(W, H, focal_length)

    pp = pinhole_calib.get_principal_point()
    fl = pinhole_calib.get_focal_lengths()
    pinhole_K = np.array(
        [
            [fl[0], 0.0, pp[0]],
            [0.0, fl[1], pp[1]],
            [0.0, 0.0, 1.0],
        ],
        dtype=np.float64,
    )

    return T_device_camera, fisheye_calib, pinhole_calib, pinhole_K