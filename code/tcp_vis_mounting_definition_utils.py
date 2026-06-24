#!/usr/bin/env python3

from __future__ import annotations

import math
from typing import Any

import numpy as np
import yaml


def _normalize(vec: np.ndarray) -> np.ndarray:
    arr = np.asarray(vec, dtype=float).reshape(3)
    norm = float(np.linalg.norm(arr))
    if norm < 1e-12:
        raise ValueError("Vector norm too small.")
    return arr / norm


def quat_xyzw_to_rot(q: list[float] | np.ndarray) -> np.ndarray:
    x, y, z, w = [float(v) for v in q]
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def rot_to_quat_xyzw(rotation: np.ndarray) -> list[float]:
    m = np.asarray(rotation, dtype=float).reshape(3, 3)
    trace = float(np.trace(m))
    if trace > 0.0:
        s = math.sqrt(trace + 1.0) * 2.0
        w = 0.25 * s
        x = (m[2, 1] - m[1, 2]) / s
        y = (m[0, 2] - m[2, 0]) / s
        z = (m[1, 0] - m[0, 1]) / s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2]) * 2.0
        w = (m[2, 1] - m[1, 2]) / s
        x = 0.25 * s
        y = (m[0, 1] + m[1, 0]) / s
        z = (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2]) * 2.0
        w = (m[0, 2] - m[2, 0]) / s
        x = (m[0, 1] + m[1, 0]) / s
        y = 0.25 * s
        z = (m[1, 2] + m[2, 1]) / s
    else:
        s = math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1]) * 2.0
        w = (m[1, 0] - m[0, 1]) / s
        x = (m[0, 2] + m[2, 0]) / s
        y = (m[1, 2] + m[2, 1]) / s
        z = 0.25 * s
    q = np.array([x, y, z, w], dtype=float)
    q /= np.linalg.norm(q)
    return [float(v) for v in q.tolist()]


def make_transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    t = np.eye(4, dtype=float)
    t[:3, :3] = np.asarray(rotation, dtype=float).reshape(3, 3)
    t[:3, 3] = np.asarray(translation, dtype=float).reshape(3)
    return t


def invert_transform(transform: np.ndarray) -> np.ndarray:
    rotation = transform[:3, :3]
    translation = transform[:3, 3]
    out = np.eye(4, dtype=float)
    out[:3, :3] = rotation.T
    out[:3, 3] = -rotation.T @ translation
    return out


def rotation_angle_deg(rotation: np.ndarray) -> float:
    trace = float(np.trace(np.asarray(rotation, dtype=float).reshape(3, 3)))
    cos_theta = max(-1.0, min(1.0, (trace - 1.0) * 0.5))
    return float(math.degrees(math.acos(cos_theta)))


def transform_pose_dict(transform: np.ndarray) -> dict[str, Any]:
    t = np.asarray(transform[:3, 3], dtype=float)
    q = rot_to_quat_xyzw(transform[:3, :3])
    return {
        "translation": [float(v) for v in t.tolist()],
        "rotation_xyzw": q,
        "translation_norm_mm": float(np.linalg.norm(t) * 1000.0),
    }


def load_mounting_definition(path: str) -> dict[str, Any]:
    with open(path, "r", encoding="utf-8") as f:
        payload = yaml.safe_load(f) or {}
    md = payload["mounting_definition"]
    translation = np.array(
        [
            float(md["translation_m"]["x"]),
            float(md["translation_m"]["y"]),
            float(md["translation_m"]["z"]),
        ],
        dtype=float,
    )
    normal = _normalize(
        np.array(
            [
                float(md["board_normal_link6"]["x"]),
                float(md["board_normal_link6"]["y"]),
                float(md["board_normal_link6"]["z"]),
            ],
            dtype=float,
        )
    )
    top_raw = np.array(
        [
            float(md["board_top_edge_link6"]["x"]),
            float(md["board_top_edge_link6"]["y"]),
            float(md["board_top_edge_link6"]["z"]),
        ],
        dtype=float,
    )
    top = _normalize(top_raw - float(np.dot(top_raw, normal)) * normal)
    right = _normalize(np.cross(normal, top))

    convention = str((payload.get("metadata") or {}).get("frame_convention", "x_normal_y_top_z_cross")).strip()
    if convention == 'apriltag_z_normal_y_down_x_right':
        x_axis = right
        y_axis = -top
        z_axis = normal
    else:
        x_axis = normal
        y_axis = top
        z_axis = _normalize(np.cross(x_axis, y_axis))

    rotation = np.column_stack([x_axis, y_axis, z_axis])
    if float(np.linalg.det(rotation)) < 0.0:
        rotation[:, 2] *= -1.0
    transform = make_transform(rotation, translation)
    return {
        "path": path,
        "raw": payload,
        "translation": translation,
        "rotation": rotation,
        "transform": transform,
        "x_axis": rotation[:, 0].copy(),
        "y_axis": rotation[:, 1].copy(),
        "z_axis": rotation[:, 2].copy(),
        "frame_convention": convention,
        "physical_normal_axis": normal.copy(),
        "physical_top_axis": top.copy(),
        "physical_right_axis": right.copy(),
    }


def compare_transform_to_definition(
    observed_transform: np.ndarray,
    definition: dict[str, Any],
    axis_unit: np.ndarray | None = None,
) -> dict[str, Any]:
    observed = np.asarray(observed_transform, dtype=float).reshape(4, 4)
    nominal = np.asarray(definition["transform"], dtype=float).reshape(4, 4)
    err = invert_transform(nominal) @ observed

    observed_t = observed[:3, 3]
    nominal_t = nominal[:3, 3]
    out = {
        "observed_gripper_T_target": transform_pose_dict(observed),
        "nominal_gripper_T_target": transform_pose_dict(nominal),
        "translation_delta_mm": float(np.linalg.norm(err[:3, 3]) * 1000.0),
        "rotation_delta_deg": rotation_angle_deg(err[:3, :3]),
        "translation_delta_in_nominal_frame_m": [float(v) for v in err[:3, 3].tolist()],
    }
    if axis_unit is not None:
        axis = _normalize(np.asarray(axis_unit, dtype=float))
        observed_axial_m = float(np.dot(observed_t, axis))
        nominal_axial_m = float(np.dot(nominal_t, axis))
        observed_radial_m = float(np.linalg.norm(observed_t - observed_axial_m * axis))
        nominal_radial_m = float(np.linalg.norm(nominal_t - nominal_axial_m * axis))
        out.update(
            {
                "observed_axial_component_mm": float(observed_axial_m * 1000.0),
                "observed_radial_component_mm": float(observed_radial_m * 1000.0),
                "nominal_axial_component_mm": float(nominal_axial_m * 1000.0),
                "nominal_radial_component_mm": float(nominal_radial_m * 1000.0),
                "observed_minus_nominal_axial_mm": float((observed_axial_m - nominal_axial_m) * 1000.0),
                "observed_minus_nominal_radial_mm": float((observed_radial_m - nominal_radial_m) * 1000.0),
            }
        )
    return out
