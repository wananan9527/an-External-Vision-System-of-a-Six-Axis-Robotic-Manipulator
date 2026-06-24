#!/usr/bin/env python3

import argparse
import math
import os
import sys
import xml.etree.ElementTree as ET
from collections import Counter
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np
import yaml
from scipy.optimize import least_squares

SCRIPT_DIR = Path(__file__).resolve().parent
RELEASE_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(SCRIPT_DIR))
from handeye_tools.transform_utils import (  # type: ignore
    average_transforms,
    invert_transform,
    rotation_matrix_angle_deg,
    transform_dict_to_matrix,
    transform_matrix_to_dict,
)
from tcp_vis_mounting_definition_utils import compare_transform_to_definition, load_mounting_definition


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "High-tier TCP-full second-pass kinematic identification fit/eval script. "
            "Fits link6/TCP_vis target mounting, joint zero offsets, and selected "
            "URDF joint-origin corrections on the TCP-full train set, then evaluates "
            "baseline vs identified model on TCP-full grid and random test sets."
        )
    )
    parser.add_argument("--train-file", default=str(RELEASE_ROOT / "data/global_model/datasets/dataset_global_train_pnp_unflipped.yaml"))
    parser.add_argument("--grid-test-file", default=str(RELEASE_ROOT / "data/global_model/datasets/dataset_global_grid_test_pnp_unflipped.yaml"))
    parser.add_argument("--random-test-file", default=str(RELEASE_ROOT / "data/global_model/datasets/dataset_global_random_test_pnp_unflipped.yaml"))
    parser.add_argument("--output-file", default=str(RELEASE_ROOT / "derived/model_geometric_identification_refit.yaml"))
    parser.add_argument(
        "--fixed-gripper-target-file",
        default="",
        help=(
            "Optional YAML file that provides a fixed gripper_T_target transform. "
            "When set, identify will not optimize gripper_T_target and will only fit "
            "joint/origin corrections. Accepted sources include selected_result.base_T_camera "
            "from tcp_vis_nominal_runtime-style files or a direct gripper_T_target field."
        ),
    )
    parser.add_argument(
        "--urdf-file",
        default=str(RELEASE_ROOT / "data/global_model/metadata/robot_urdf_model.urdf"),
    )
    parser.add_argument("--base-frame", default="")
    parser.add_argument("--gripper-frame", default="")
    parser.add_argument(
        "--active-joints",
        default="auto",
        help="auto / none / joint1,joint2,...",
    )
    parser.add_argument(
        "--origin-xyz-joints",
        default="auto",
        help="auto / none / joint1,joint2,...",
    )
    parser.add_argument(
        "--origin-rpy-joints",
        default="none",
        help="none / auto / joint1,joint2,...",
    )
    parser.add_argument("--min-joint-span-deg", type=float, default=5.0)
    parser.add_argument("--max-joint-offset-deg", type=float, default=25.0)
    parser.add_argument("--joint-offset-prior-std-deg", type=float, default=4.0)
    parser.add_argument("--max-origin-xyz-delta-mm", type=float, default=10.0)
    parser.add_argument("--origin-xyz-prior-std-mm", type=float, default=3.0)
    parser.add_argument("--max-origin-rpy-delta-deg", type=float, default=3.0)
    parser.add_argument("--origin-rpy-prior-std-deg", type=float, default=0.8)
    parser.add_argument("--translation-sigma-m", type=float, default=0.01)
    parser.add_argument("--rotation-sigma-deg", type=float, default=3.0)
    parser.add_argument("--restarts", type=int, default=12)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--allow-mounting-sanity-failure",
        action="store_true",
        help=(
            "Allow optimization to continue even if raw train samples do not behave like a "
            "fixed link6<-target rigid transform."
        ),
    )
    parser.add_argument("--mounting-rigid-translation-threshold-mm", type=float, default=25.0)
    parser.add_argument("--mounting-rigid-rotation-threshold-deg", type=float, default=8.0)
    parser.add_argument("--mounting-axis-radial-threshold-mm", type=float, default=25.0)
    parser.add_argument("--mounting-axis-distance-threshold-mm", type=float, default=20.0)
    parser.add_argument("--mounting-definition-file", default="")
    parser.add_argument("--mounting-definition-translation-threshold-mm", type=float, default=20.0)
    parser.add_argument("--mounting-definition-rotation-threshold-deg", type=float, default=10.0)
    parser.add_argument(
        "--train-source-weight",
        action="append",
        default=[],
        help="Optional per-source train weight, format source_session_name=weight.",
    )
    parser.add_argument("--default-train-source-weight", type=float, default=1.0)
    return parser.parse_args()


def _parse_vec3(text: str | None, default: tuple[float, float, float]) -> np.ndarray:
    if not text:
        return np.array(default, dtype=float)
    vals = [float(x) for x in text.replace(",", " ").split()]
    if len(vals) != 3:
        raise ValueError(f"Expected 3 values, got: {text}")
    return np.array(vals, dtype=float)


def _rpy_to_rot(rpy: np.ndarray) -> np.ndarray:
    r, p, y = float(rpy[0]), float(rpy[1]), float(rpy[2])
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=float)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=float)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=float)
    return rz @ ry @ rx


def _axis_angle_to_rot(axis: np.ndarray, angle: float) -> np.ndarray:
    axis = np.asarray(axis, dtype=float).reshape(3)
    n = float(np.linalg.norm(axis))
    if n < 1e-12:
        return np.eye(3, dtype=float)
    axis = axis / n
    x, y, z = axis
    c = math.cos(float(angle))
    s = math.sin(float(angle))
    v = 1.0 - c
    return np.array(
        [
            [x * x * v + c, x * y * v - z * s, x * z * v + y * s],
            [y * x * v + z * s, y * y * v + c, y * z * v - x * s],
            [z * x * v - y * s, z * y * v + x * s, z * z * v + c],
        ],
        dtype=float,
    )


def _make_transform(rotation: np.ndarray, translation: np.ndarray) -> np.ndarray:
    t = np.eye(4, dtype=float)
    t[:3, :3] = np.asarray(rotation, dtype=float).reshape(3, 3)
    t[:3, 3] = np.asarray(translation, dtype=float).reshape(3)
    return t


def _rot_to_rotvec(rotation: np.ndarray) -> np.ndarray:
    vec, _ = cv2.Rodrigues(np.asarray(rotation, dtype=float).reshape(3, 3))
    return vec.reshape(3)


def _rotvec_to_rot(rotvec: np.ndarray) -> np.ndarray:
    rot, _ = cv2.Rodrigues(np.asarray(rotvec, dtype=float).reshape(3))
    return rot


def _se3_from_parts(translation: np.ndarray, rotvec: np.ndarray) -> np.ndarray:
    return _make_transform(_rotvec_to_rot(rotvec), translation)


@dataclass
class JointSpec:
    name: str
    joint_type: str
    parent_link: str
    child_link: str
    origin_xyz: np.ndarray
    origin_rpy: np.ndarray
    axis: np.ndarray


@dataclass
class IdentifySample:
    index: int
    pose_label: str
    template_label: str
    target_scale: float | None
    joint_positions_rad: dict[str, float]
    base_t_gripper_measured: np.ndarray
    base_t_target_runtime: np.ndarray
    decision_margin: float | None
    camera_tf_age_sec: float | None
    source_session_name: str


def _load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def _load_dataset(path: str) -> tuple[dict, list[IdentifySample]]:
    payload = _load_yaml(path)
    metadata = payload.get("metadata", {})
    default_source_session_name = str(metadata.get("session_name", Path(path).stem))
    samples = []
    for raw in payload.get("samples", []):
        if "base_T_gripper" not in raw or "base_T_target_runtime" not in raw:
            continue
        joints = raw.get("joint_positions_rad")
        if not isinstance(joints, dict):
            continue
        samples.append(
            IdentifySample(
                index=int(raw.get("index", len(samples))),
                pose_label=str(raw.get("pose_label", f"sample_{len(samples):03d}")),
                template_label=str(raw.get("template_label", "")),
                target_scale=(
                    None if raw.get("target_scale") is None else float(raw.get("target_scale"))
                ),
                joint_positions_rad={str(k): float(v) for k, v in joints.items()},
                base_t_gripper_measured=transform_dict_to_matrix(raw["base_T_gripper"]),
                base_t_target_runtime=transform_dict_to_matrix(raw["base_T_target_runtime"]),
                decision_margin=(
                    None if raw.get("decision_margin") is None else float(raw.get("decision_margin"))
                ),
                camera_tf_age_sec=(
                    None
                    if raw.get("camera_target_tf_age_sec_mean") is None
                    else float(raw.get("camera_target_tf_age_sec_mean"))
                ),
                source_session_name=str(raw.get("source_session_name", default_source_session_name)),
            )
        )
    if not samples:
        raise ValueError(f"No valid samples in {path}")
    return metadata, samples


def _load_urdf_joints(urdf_file: str) -> dict[str, JointSpec]:
    tree = ET.parse(urdf_file)
    root = tree.getroot()
    by_child: dict[str, JointSpec] = {}
    for je in root.findall("joint"):
        parent_e = je.find("parent")
        child_e = je.find("child")
        if parent_e is None or child_e is None:
            continue
        origin_e = je.find("origin")
        axis_e = je.find("axis")
        spec = JointSpec(
            name=je.attrib.get("name", ""),
            joint_type=je.attrib.get("type", "fixed"),
            parent_link=parent_e.attrib.get("link", ""),
            child_link=child_e.attrib.get("link", ""),
            origin_xyz=(
                _parse_vec3(origin_e.attrib.get("xyz"), (0.0, 0.0, 0.0))
                if origin_e is not None
                else np.zeros(3, dtype=float)
            ),
            origin_rpy=(
                _parse_vec3(origin_e.attrib.get("rpy"), (0.0, 0.0, 0.0))
                if origin_e is not None
                else np.zeros(3, dtype=float)
            ),
            axis=(
                _parse_vec3(axis_e.attrib.get("xyz"), (1.0, 0.0, 0.0))
                if axis_e is not None
                else np.array([1.0, 0.0, 0.0], dtype=float)
            ),
        )
        by_child[spec.child_link] = spec
    return by_child


def _build_chain(urdf_file: str, base_link: str, tip_link: str) -> list[JointSpec]:
    by_child = _load_urdf_joints(urdf_file)
    chain_rev = []
    link = tip_link
    while link != base_link:
        if link not in by_child:
            raise ValueError(
                f"Cannot find chain to '{link}' from base '{base_link}' in URDF '{urdf_file}'."
            )
        joint = by_child[link]
        chain_rev.append(joint)
        link = joint.parent_link
    return list(reversed(chain_rev))


def _is_movable_joint(j: JointSpec) -> bool:
    return j.joint_type in ("revolute", "continuous", "prismatic")


def _fk(
    chain: list[JointSpec],
    joint_positions_rad: dict[str, float],
    joint_offsets_rad: dict[str, float],
    origin_xyz_corr_m: dict[str, np.ndarray],
    origin_rpy_corr_rad: dict[str, np.ndarray],
) -> np.ndarray:
    t = np.eye(4, dtype=float)
    for joint in chain:
        xyz = joint.origin_xyz + origin_xyz_corr_m.get(joint.name, np.zeros(3, dtype=float))
        rpy = joint.origin_rpy + origin_rpy_corr_rad.get(joint.name, np.zeros(3, dtype=float))
        t = t @ _make_transform(_rpy_to_rot(rpy), xyz)
        if joint.joint_type in ("revolute", "continuous"):
            q = float(joint_positions_rad.get(joint.name, 0.0))
            dq = float(joint_offsets_rad.get(joint.name, 0.0))
            tj = np.eye(4, dtype=float)
            tj[:3, :3] = _axis_angle_to_rot(joint.axis, q + dq)
            t = t @ tj
        elif joint.joint_type == "prismatic":
            q = float(joint_positions_rad.get(joint.name, 0.0))
            dq = float(joint_offsets_rad.get(joint.name, 0.0))
            axis = np.asarray(joint.axis, dtype=float).reshape(3)
            n = float(np.linalg.norm(axis))
            if n > 1e-12:
                axis = axis / n
            tj = np.eye(4, dtype=float)
            tj[:3, 3] = axis * (q + dq)
            t = t @ tj
    return t


def _circular_span_deg(vals_rad: np.ndarray) -> float:
    vals_deg = np.degrees(np.asarray(vals_rad, dtype=float))
    if vals_deg.size <= 1:
        return 0.0
    wrapped = np.mod(vals_deg, 360.0)
    wrapped.sort()
    gaps = np.diff(wrapped)
    wrap_gap = wrapped[0] + 360.0 - wrapped[-1]
    max_gap = float(np.max(np.concatenate([gaps, np.array([wrap_gap], dtype=float)])))
    return float(360.0 - max_gap)


def _joint_span_deg(samples: list[IdentifySample], joint_names: list[str]) -> dict[str, float]:
    out = {}
    for name in joint_names:
        vals = np.array([s.joint_positions_rad[name] for s in samples], dtype=float)
        raw_span_deg = float((np.max(vals) - np.min(vals)) * 180.0 / math.pi)
        circular_span_deg = _circular_span_deg(vals)
        # Joint logs are wrapped to [-pi, pi], so use the smaller circular arc when
        # raw span is inflated by the wrap boundary.
        out[name] = min(raw_span_deg, circular_span_deg)
    return out


def _parse_name_set(text: str) -> tuple[str, list[str]]:
    t = text.strip().lower()
    if t in ("auto", "none", ""):
        return t, []
    return "explicit", [x.strip() for x in text.split(",") if x.strip()]


def _select_active_joints(text: str, available: list[str], spans_deg: dict[str, float], min_span_deg: float) -> list[str]:
    mode, names = _parse_name_set(text)
    if mode == "none":
        return []
    if mode == "explicit":
        missing = [n for n in names if n not in available]
        if missing:
            raise ValueError(f"Unknown joints in --active-joints: {missing}")
        return names
    cand = [n for n in available if spans_deg.get(n, 0.0) >= min_span_deg]
    if cand:
        return cand
    ranked = sorted(available, key=lambda n: spans_deg.get(n, 0.0), reverse=True)
    return ranked[: min(3, len(ranked))]


def _select_origin_xyz_joints(
    text: str,
    available: list[str],
    spans_deg: dict[str, float],
    min_span_deg: float,
) -> list[str]:
    mode, names = _parse_name_set(text)
    if mode == "none":
        return []
    if mode == "explicit":
        missing = [n for n in names if n not in available]
        if missing:
            raise ValueError(f"Unknown joints in --origin-xyz-joints: {missing}")
        return names
    interior = available[1:-1] if len(available) > 2 else list(available)
    cand = [n for n in interior if spans_deg.get(n, 0.0) >= min_span_deg]
    if cand:
        return cand
    ranked = sorted(interior, key=lambda n: spans_deg.get(n, 0.0), reverse=True)
    return ranked[: min(3, len(ranked))]


def _select_origin_rpy_joints(
    text: str,
    available: list[str],
    spans_deg: dict[str, float],
    min_span_deg: float,
) -> list[str]:
    mode, names = _parse_name_set(text)
    if mode == "none":
        return []
    if mode == "explicit":
        missing = [n for n in names if n not in available]
        if missing:
            raise ValueError(f"Unknown joints in --origin-rpy-joints: {missing}")
        return names
    interior = available[1:-1] if len(available) > 2 else list(available)
    cand = [n for n in interior if spans_deg.get(n, 0.0) >= min_span_deg]
    if cand:
        return cand[: min(2, len(cand))]
    ranked = sorted(interior, key=lambda n: spans_deg.get(n, 0.0), reverse=True)
    return ranked[: min(2, len(ranked))]


def _estimate_baseline_gripper_target(train_samples: list[IdentifySample]) -> np.ndarray:
    candidates = [
        invert_transform(sample.base_t_gripper_measured) @ sample.base_t_target_runtime
        for sample in train_samples
    ]
    return average_transforms(candidates)


def _load_fixed_gripper_target(path: str) -> np.ndarray:
    payload = _load_yaml(path)
    if "gripper_T_target" in payload:
        return transform_dict_to_matrix(payload["gripper_T_target"])
    identified_fit = payload.get("identified_fit") or {}
    if "gripper_T_target" in identified_fit:
        return transform_dict_to_matrix(identified_fit["gripper_T_target"])
    baseline_fit = payload.get("baseline_fit") or {}
    if "gripper_T_target" in baseline_fit:
        return transform_dict_to_matrix(baseline_fit["gripper_T_target"])
    selected_result = payload.get("selected_result") or {}
    if "base_T_camera" in selected_result:
        # tcp_vis_nominal_runtime-style files store link6->tcp_vis in base_T_camera for
        # static tf publication reuse. Here we intentionally reinterpret it as gripper_T_target.
        return transform_dict_to_matrix(selected_result["base_T_camera"])
    raise ValueError(
        f"Could not find fixed gripper_T_target transform in {path}. "
        "Expected one of: gripper_T_target, identified_fit.gripper_T_target, "
        "baseline_fit.gripper_T_target, or selected_result.base_T_camera."
    )


def _build_x0(
    gripper_t_target: np.ndarray,
    active_joints: list[str],
    origin_xyz_joints: list[str],
    origin_rpy_joints: list[str],
    fixed_gripper_t_target: np.ndarray | None = None,
) -> np.ndarray:
    n_prefix = 0 if fixed_gripper_t_target is not None else 6
    x = np.zeros(
        n_prefix + len(active_joints) + 3 * len(origin_xyz_joints) + 3 * len(origin_rpy_joints),
        dtype=float,
    )
    if fixed_gripper_t_target is None:
        x[0:3] = gripper_t_target[:3, 3]
        x[3:6] = _rot_to_rotvec(gripper_t_target[:3, :3])
    return x


def _unpack_params(
    x: np.ndarray,
    active_joints: list[str],
    origin_xyz_joints: list[str],
    origin_rpy_joints: list[str],
    fixed_gripper_t_target: np.ndarray | None = None,
) -> tuple[np.ndarray, dict[str, float], dict[str, np.ndarray], dict[str, np.ndarray]]:
    if fixed_gripper_t_target is None:
        gripper_t_target = _se3_from_parts(x[0:3], x[3:6])
        p = 6
    else:
        gripper_t_target = np.asarray(fixed_gripper_t_target, dtype=float).reshape(4, 4)
        p = 0
    offsets = {name: float(val) for name, val in zip(active_joints, x[p : p + len(active_joints)])}
    p += len(active_joints)
    xyz_vec = x[p : p + 3 * len(origin_xyz_joints)]
    xyz_corr = {
        name: np.array(xyz_vec[3 * i : 3 * i + 3], dtype=float)
        for i, name in enumerate(origin_xyz_joints)
    }
    p += 3 * len(origin_xyz_joints)
    rpy_vec = x[p : p + 3 * len(origin_rpy_joints)]
    rpy_corr = {
        name: np.array(rpy_vec[3 * i : 3 * i + 3], dtype=float)
        for i, name in enumerate(origin_rpy_joints)
    }
    return gripper_t_target, offsets, xyz_corr, rpy_corr


def _build_residual(
    samples: list[IdentifySample],
    chain: list[JointSpec],
    active_joints: list[str],
    origin_xyz_joints: list[str],
    origin_rpy_joints: list[str],
    translation_sigma_m: float,
    rotation_sigma_rad: float,
    joint_prior_std_rad: float,
    xyz_prior_std_m: float,
    rpy_prior_std_rad: float,
    source_weights: dict[str, float],
    default_source_weight: float,
    fixed_gripper_t_target: np.ndarray | None,
):
    def residual(x: np.ndarray) -> np.ndarray:
        gripper_t_target, offsets, xyz_corr, rpy_corr = _unpack_params(
            x, active_joints, origin_xyz_joints, origin_rpy_joints, fixed_gripper_t_target=fixed_gripper_t_target
        )
        p0 = 0 if fixed_gripper_t_target is not None else 6
        vals = []
        for sample in samples:
            sample_weight = float(source_weights.get(sample.source_session_name, default_source_weight))
            if sample_weight <= 0.0:
                raise ValueError(f"Non-positive train sample weight for source '{sample.source_session_name}'")
            residual_scale = math.sqrt(sample_weight)
            base_t_gripper = _fk(chain, sample.joint_positions_rad, offsets, xyz_corr, rpy_corr)
            pred = base_t_gripper @ gripper_t_target
            err = invert_transform(pred) @ sample.base_t_target_runtime
            vals.extend((err[:3, 3] / translation_sigma_m * residual_scale).tolist())
            vals.extend((_rot_to_rotvec(err[:3, :3]) / rotation_sigma_rad * residual_scale).tolist())
        if active_joints and joint_prior_std_rad > 0.0:
            vals.extend((x[p0 : p0 + len(active_joints)] / joint_prior_std_rad).tolist())
        if origin_xyz_joints and xyz_prior_std_m > 0.0:
            p = p0 + len(active_joints)
            vals.extend((x[p : p + 3 * len(origin_xyz_joints)] / xyz_prior_std_m).tolist())
            p += 3 * len(origin_xyz_joints)
        else:
            p = p0 + len(active_joints) + 3 * len(origin_xyz_joints)
        if origin_rpy_joints and rpy_prior_std_rad > 0.0:
            vals.extend((x[p : p + 3 * len(origin_rpy_joints)] / rpy_prior_std_rad).tolist())
        return np.array(vals, dtype=float)

    return residual


def _optimize(
    samples: list[IdentifySample],
    chain: list[JointSpec],
    active_joints: list[str],
    origin_xyz_joints: list[str],
    origin_rpy_joints: list[str],
    init_gripper_t_target: np.ndarray,
    args: argparse.Namespace,
    source_weights: dict[str, float],
    default_source_weight: float,
    fixed_gripper_t_target: np.ndarray | None = None,
) -> np.ndarray:
    x0 = _build_x0(
        init_gripper_t_target,
        active_joints,
        origin_xyz_joints,
        origin_rpy_joints,
        fixed_gripper_t_target=fixed_gripper_t_target,
    )
    lb = np.full_like(x0, -np.inf, dtype=float)
    ub = np.full_like(x0, np.inf, dtype=float)
    p0 = 0 if fixed_gripper_t_target is not None else 6
    if active_joints:
        lim = math.radians(float(args.max_joint_offset_deg))
        lb[p0 : p0 + len(active_joints)] = -lim
        ub[p0 : p0 + len(active_joints)] = +lim
    if origin_xyz_joints:
        p = p0 + len(active_joints)
        lim = float(args.max_origin_xyz_delta_mm) * 1e-3
        lb[p : p + 3 * len(origin_xyz_joints)] = -lim
        ub[p : p + 3 * len(origin_xyz_joints)] = +lim
    if origin_rpy_joints:
        p = p0 + len(active_joints) + 3 * len(origin_xyz_joints)
        lim = math.radians(float(args.max_origin_rpy_delta_deg))
        lb[p : p + 3 * len(origin_rpy_joints)] = -lim
        ub[p : p + 3 * len(origin_rpy_joints)] = +lim

    residual = _build_residual(
        samples=samples,
        chain=chain,
        active_joints=active_joints,
        origin_xyz_joints=origin_xyz_joints,
        origin_rpy_joints=origin_rpy_joints,
        translation_sigma_m=float(args.translation_sigma_m),
        rotation_sigma_rad=math.radians(float(args.rotation_sigma_deg)),
        joint_prior_std_rad=math.radians(float(args.joint_offset_prior_std_deg)),
        xyz_prior_std_m=float(args.origin_xyz_prior_std_mm) * 1e-3,
        rpy_prior_std_rad=math.radians(float(args.origin_rpy_prior_std_deg)),
        source_weights=source_weights,
        default_source_weight=float(default_source_weight),
        fixed_gripper_t_target=fixed_gripper_t_target,
    )

    rng = np.random.default_rng(int(args.seed))
    starts = [x0]
    for _ in range(max(0, int(args.restarts))):
        d = np.zeros_like(x0)
        if fixed_gripper_t_target is None:
            d[0:3] = rng.normal(0.0, 0.015, size=3)
            d[3:6] = rng.normal(0.0, math.radians(4.0), size=3)
        if active_joints:
            d[p0 : p0 + len(active_joints)] = rng.normal(
                0.0, math.radians(2.0), size=len(active_joints)
            )
        if origin_xyz_joints:
            p = p0 + len(active_joints)
            d[p : p + 3 * len(origin_xyz_joints)] = rng.normal(
                0.0, 0.002, size=3 * len(origin_xyz_joints)
            )
        if origin_rpy_joints:
            p = p0 + len(active_joints) + 3 * len(origin_xyz_joints)
            d[p : p + 3 * len(origin_rpy_joints)] = rng.normal(
                0.0, math.radians(0.5), size=3 * len(origin_rpy_joints)
            )
        starts.append(np.clip(x0 + d, lb, ub))

    best_x = None
    best_cost = np.inf
    for start in starts:
        result = least_squares(
            residual,
            start,
            bounds=(lb, ub),
            method="trf",
            loss="soft_l1",
            f_scale=1.0,
            max_nfev=6000,
            xtol=1e-9,
            ftol=1e-9,
            gtol=1e-9,
        )
        if float(result.cost) < best_cost:
            best_cost = float(result.cost)
            best_x = result.x.copy()
    if best_x is None:
        raise RuntimeError("Identification optimization failed.")
    return best_x


def _quality_from_errors(rows: list[dict]) -> dict:
    te = np.array([row["translation_error_m"] for row in rows], dtype=float)
    re = np.array([row["rotation_error_deg"] for row in rows], dtype=float)
    return {
        "sample_count": int(len(rows)),
        "mean_translation_error_m": float(np.mean(te)),
        "median_translation_error_m": float(np.median(te)),
        "p95_translation_error_m": float(np.percentile(te, 95)),
        "max_translation_error_m": float(np.max(te)),
        "mean_rotation_error_deg": float(np.mean(re)),
        "median_rotation_error_deg": float(np.median(re)),
        "p95_rotation_error_deg": float(np.percentile(re, 95)),
        "max_rotation_error_deg": float(np.max(re)),
    }


def _evaluate_baseline(samples: list[IdentifySample], gripper_t_target: np.ndarray) -> tuple[list[dict], dict]:
    rows = []
    for sample in samples:
        pred = sample.base_t_gripper_measured @ gripper_t_target
        err = invert_transform(pred) @ sample.base_t_target_runtime
        rows.append(
            {
                "index": int(sample.index),
                "pose_label": sample.pose_label,
                "template_label": sample.template_label,
                "target_scale": sample.target_scale,
                "decision_margin": sample.decision_margin,
                "camera_tf_age_sec": sample.camera_tf_age_sec,
                "translation_error_m": float(np.linalg.norm(err[:3, 3])),
                "rotation_error_deg": float(rotation_matrix_angle_deg(err[:3, :3])),
            }
        )
    return rows, _quality_from_errors(rows)


def _evaluate_identified(
    samples: list[IdentifySample],
    chain: list[JointSpec],
    gripper_t_target: np.ndarray,
    offsets: dict[str, float],
    origin_xyz_corr_m: dict[str, np.ndarray],
    origin_rpy_corr_rad: dict[str, np.ndarray],
) -> tuple[list[dict], dict]:
    rows = []
    for sample in samples:
        pred = _fk(
            chain,
            sample.joint_positions_rad,
            offsets,
            origin_xyz_corr_m,
            origin_rpy_corr_rad,
        ) @ gripper_t_target
        err = invert_transform(pred) @ sample.base_t_target_runtime
        rows.append(
            {
                "index": int(sample.index),
                "pose_label": sample.pose_label,
                "template_label": sample.template_label,
                "target_scale": sample.target_scale,
                "decision_margin": sample.decision_margin,
                "camera_tf_age_sec": sample.camera_tf_age_sec,
                "translation_error_m": float(np.linalg.norm(err[:3, 3])),
                "rotation_error_deg": float(rotation_matrix_angle_deg(err[:3, :3])),
            }
        )
    return rows, _quality_from_errors(rows)


def _dataset_summary(samples: list[IdentifySample]) -> dict:
    margins = np.array([s.decision_margin for s in samples if s.decision_margin is not None], dtype=float)
    ages = np.array([s.camera_tf_age_sec for s in samples if s.camera_tf_age_sec is not None], dtype=float)
    return {
        "sample_count": int(len(samples)),
        "template_label_counts": dict(Counter(s.template_label for s in samples)),
        "source_session_name_counts": dict(Counter(s.source_session_name for s in samples)),
        "decision_margin_mean": float(np.mean(margins)) if margins.size else None,
        "decision_margin_min": float(np.min(margins)) if margins.size else None,
        "camera_tf_age_mean_sec": float(np.mean(ages)) if ages.size else None,
        "camera_tf_age_max_sec": float(np.max(ages)) if ages.size else None,
    }


def _joint_axis_from_urdf(urdf_file: str, gripper_frame: str) -> np.ndarray | None:
    joints_by_child = _load_urdf_joints(urdf_file)
    joint = joints_by_child.get(gripper_frame)
    if joint is None:
        return None
    axis = np.asarray(joint.axis, dtype=float).reshape(3)
    norm = float(np.linalg.norm(axis))
    if norm < 1e-12:
        return None
    return axis / norm


def _raw_gripper_target_transforms(samples: list[IdentifySample]) -> list[np.ndarray]:
    return [
        invert_transform(sample.base_t_gripper_measured) @ sample.base_t_target_runtime
        for sample in samples
    ]


def _mean_transform_pose(transform: np.ndarray) -> dict:
    pose = transform_matrix_to_dict(transform)
    pose["translation_norm_mm"] = float(np.linalg.norm(np.asarray(pose["translation"], dtype=float)) * 1000.0)
    return pose


def _raw_mounting_summary(
    samples: list[IdentifySample],
    urdf_file: str,
    gripper_frame: str,
    expected_distance_mm: float | None,
    mounting_definition: dict | None,
    home_joint_positions_rad: dict[str, float] | None,
    rigid_translation_threshold_mm: float,
    rigid_rotation_threshold_deg: float,
    axis_radial_threshold_mm: float,
    axis_distance_threshold_mm: float,
    mounting_definition_translation_threshold_mm: float,
    mounting_definition_rotation_threshold_deg: float,
) -> dict:
    transforms = _raw_gripper_target_transforms(samples)
    mean_transform = average_transforms(transforms)

    pose_to_mean_translation_mm = []
    pose_to_mean_rotation_deg = []
    for transform in transforms:
        err = invert_transform(mean_transform) @ transform
        pose_to_mean_translation_mm.append(float(np.linalg.norm(err[:3, 3]) * 1000.0))
        pose_to_mean_rotation_deg.append(float(rotation_matrix_angle_deg(err[:3, :3])))

    out = {
        "mean_gripper_T_target": _mean_transform_pose(mean_transform),
        "pose_to_mean_translation_mean_mm": float(np.mean(pose_to_mean_translation_mm)),
        "pose_to_mean_translation_p95_mm": float(np.percentile(pose_to_mean_translation_mm, 95)),
        "pose_to_mean_rotation_mean_deg": float(np.mean(pose_to_mean_rotation_deg)),
        "pose_to_mean_rotation_p95_deg": float(np.percentile(pose_to_mean_rotation_deg, 95)),
    }

    axis_unit = None
    if gripper_frame == "link6":
        axis_unit = _joint_axis_from_urdf(urdf_file, gripper_frame)
    if axis_unit is not None and expected_distance_mm is not None:
        axial_components_mm = []
        radial_components_mm = []
        for transform in transforms:
            translation_m = np.asarray(transform[:3, 3], dtype=float)
            axial_m = float(np.dot(translation_m, axis_unit))
            radial_m = float(np.linalg.norm(translation_m - axial_m * axis_unit))
            axial_components_mm.append(axial_m * 1000.0)
            radial_components_mm.append(radial_m * 1000.0)
        out["joint_axis_link6"] = [float(x) for x in axis_unit.tolist()]
        out["expected_distance_mm"] = float(expected_distance_mm)
        out["axial_component_mean_mm"] = float(np.mean(axial_components_mm))
        out["axial_component_std_mm"] = float(np.std(axial_components_mm))
        out["radial_component_mean_mm"] = float(np.mean(radial_components_mm))
        out["radial_component_p95_mm"] = float(np.percentile(radial_components_mm, 95))

    if mounting_definition is not None:
        out["mounting_definition_compare"] = compare_transform_to_definition(
            mean_transform,
            mounting_definition,
            axis_unit=axis_unit,
        )

    home_joint6 = None
    if isinstance(home_joint_positions_rad, dict) and "joint6" in home_joint_positions_rad:
        home_joint6 = float(home_joint_positions_rad["joint6"])
    if home_joint6 is not None:
        neg_transforms = []
        pos_transforms = []
        for sample, transform in zip(samples, transforms):
            joint6 = sample.joint_positions_rad.get("joint6")
            if joint6 is None:
                continue
            if float(joint6) < home_joint6:
                neg_transforms.append(transform)
            else:
                pos_transforms.append(transform)
        if neg_transforms and pos_transforms:
            neg_mean = average_transforms(neg_transforms)
            pos_mean = average_transforms(pos_transforms)
            cluster_err = invert_transform(neg_mean) @ pos_mean
            out["joint6_sign_split"] = {
                "negative_count": int(len(neg_transforms)),
                "positive_count": int(len(pos_transforms)),
                "negative_mean_gripper_T_target": _mean_transform_pose(neg_mean),
                "positive_mean_gripper_T_target": _mean_transform_pose(pos_mean),
                "cluster_translation_delta_mm": float(np.linalg.norm(cluster_err[:3, 3]) * 1000.0),
                "cluster_rotation_delta_deg": float(rotation_matrix_angle_deg(cluster_err[:3, :3])),
            }

    rigid_body_like = (
        out["pose_to_mean_translation_mean_mm"] <= float(rigid_translation_threshold_mm)
        and out["pose_to_mean_rotation_mean_deg"] <= float(rigid_rotation_threshold_deg)
    )
    on_joint6_axis_like = None
    if axis_unit is not None and expected_distance_mm is not None:
        on_joint6_axis_like = (
            out["radial_component_mean_mm"] <= float(axis_radial_threshold_mm)
            and abs(abs(out["axial_component_mean_mm"]) - float(expected_distance_mm))
            <= float(axis_distance_threshold_mm)
        )
    mounting_definition_like = None
    if mounting_definition is not None:
        compare = out["mounting_definition_compare"]
        mounting_definition_like = (
            compare["translation_delta_mm"] <= float(mounting_definition_translation_threshold_mm)
            and compare["rotation_delta_deg"] <= float(mounting_definition_rotation_threshold_deg)
        )
    verdict = {
        "rigid_body_like": bool(rigid_body_like),
        "on_joint6_axis_like": (None if on_joint6_axis_like is None else bool(on_joint6_axis_like)),
        "mounting_definition_like": (
            None if mounting_definition_like is None else bool(mounting_definition_like)
        ),
    }
    if mounting_definition_like is None:
        verdict["overall_like_fixed_rigid_mounting"] = bool(
            rigid_body_like and (True if on_joint6_axis_like is None else on_joint6_axis_like)
        )
    else:
        verdict["overall_like_fixed_rigid_mounting"] = bool(rigid_body_like and mounting_definition_like)
    out["verdict"] = verdict
    return out


def _parse_source_weights(items: list[str]) -> dict[str, float]:
    out: dict[str, float] = {}
    for item in items:
        text = str(item).strip()
        if not text:
            continue
        if "=" not in text:
            raise ValueError(f"Invalid --train-source-weight '{item}', expected source_session_name=weight")
        name, weight_text = text.split("=", 1)
        name = name.strip()
        if not name:
            raise ValueError(f"Invalid --train-source-weight '{item}', empty source_session_name")
        weight = float(weight_text.strip())
        if weight <= 0.0:
            raise ValueError(f"Invalid --train-source-weight '{item}', weight must be > 0")
        out[name] = weight
    return out


def main() -> int:
    args = parse_args()
    train_file = os.path.abspath(os.path.expanduser(args.train_file))
    grid_test_file = os.path.abspath(os.path.expanduser(args.grid_test_file))
    random_test_file = os.path.abspath(os.path.expanduser(args.random_test_file))
    output_file = os.path.abspath(os.path.expanduser(args.output_file))
    urdf_file = os.path.abspath(os.path.expanduser(args.urdf_file))

    train_payload = _load_yaml(train_file)
    train_meta, train_samples = _load_dataset(train_file)
    grid_meta, grid_samples = _load_dataset(grid_test_file)
    random_meta, random_samples = _load_dataset(random_test_file)
    train_source_weights = _parse_source_weights(list(args.train_source_weight))
    mounting_definition_file = str(args.mounting_definition_file or "").strip()
    mounting_definition = (
        load_mounting_definition(os.path.abspath(os.path.expanduser(mounting_definition_file)))
        if mounting_definition_file
        else None
    )
    fixed_gripper_target_file = str(args.fixed_gripper_target_file or "").strip()
    fixed_gripper_t_target = (
        _load_fixed_gripper_target(os.path.abspath(os.path.expanduser(fixed_gripper_target_file)))
        if fixed_gripper_target_file
        else None
    )

    base_frame = args.base_frame or train_meta.get("base_frame", "base_link")
    gripper_frame = args.gripper_frame or train_meta.get("gripper_frame", "link6")
    chain = [j for j in _build_chain(urdf_file, base_frame, gripper_frame) if _is_movable_joint(j)]
    chain_joint_names = [j.name for j in chain]
    if not chain_joint_names:
        raise ValueError("No movable joints found on base->gripper chain.")

    for sample_set_name, sample_set in (
        ("train", train_samples),
        ("grid_test", grid_samples),
        ("random_test", random_samples),
    ):
        bad = [
            sample.pose_label
            for sample in sample_set
            if any(j not in sample.joint_positions_rad for j in chain_joint_names)
        ]
        if bad:
            raise ValueError(
                f"{sample_set_name} has samples missing chain joints {chain_joint_names}: {bad[:5]}"
            )

    spans_deg = _joint_span_deg(train_samples, chain_joint_names)
    active_joints = _select_active_joints(
        text=str(args.active_joints),
        available=chain_joint_names,
        spans_deg=spans_deg,
        min_span_deg=float(args.min_joint_span_deg),
    )
    origin_xyz_joints = _select_origin_xyz_joints(
        text=str(args.origin_xyz_joints),
        available=chain_joint_names,
        spans_deg=spans_deg,
        min_span_deg=max(8.0, float(args.min_joint_span_deg)),
    )
    origin_rpy_joints = _select_origin_rpy_joints(
        text=str(args.origin_rpy_joints),
        available=chain_joint_names,
        spans_deg=spans_deg,
        min_span_deg=max(10.0, float(args.min_joint_span_deg)),
    )

    tcp_vis_definition = train_meta.get("tcp_vis_definition") or {}
    expected_distance_mm = None
    if bool(tcp_vis_definition.get("on_joint6_rotation_axis")):
        distance_m = tcp_vis_definition.get("distance_from_link6_origin_m")
        if distance_m is not None:
            expected_distance_mm = float(distance_m) * 1000.0

    raw_mounting_summary = _raw_mounting_summary(
        samples=train_samples,
        urdf_file=urdf_file,
        gripper_frame=str(gripper_frame),
        expected_distance_mm=expected_distance_mm,
        mounting_definition=mounting_definition,
        home_joint_positions_rad=((train_payload.get("home_pose") or {}).get("joint_positions_rad") or {}),
        rigid_translation_threshold_mm=float(args.mounting_rigid_translation_threshold_mm),
        rigid_rotation_threshold_deg=float(args.mounting_rigid_rotation_threshold_deg),
        axis_radial_threshold_mm=float(args.mounting_axis_radial_threshold_mm),
        axis_distance_threshold_mm=float(args.mounting_axis_distance_threshold_mm),
        mounting_definition_translation_threshold_mm=float(
            args.mounting_definition_translation_threshold_mm
        ),
        mounting_definition_rotation_threshold_deg=float(
            args.mounting_definition_rotation_threshold_deg
        ),
    )
    mounting_verdict = raw_mounting_summary["verdict"]
    if not bool(mounting_verdict["overall_like_fixed_rigid_mounting"]):
        print("")
        print("TCP-full identify precheck: raw mounting sanity failed")
        print(
            "  rigid consistency: "
            f"mean_t={raw_mounting_summary['pose_to_mean_translation_mean_mm']:.3f} mm  "
            f"mean_r={raw_mounting_summary['pose_to_mean_rotation_mean_deg']:.3f} deg"
        )
        if raw_mounting_summary.get("radial_component_mean_mm") is not None:
            print(
                "  on-axis consistency: "
                f"axial_mean={raw_mounting_summary['axial_component_mean_mm']:.3f} mm  "
                f"radial_mean={raw_mounting_summary['radial_component_mean_mm']:.3f} mm  "
                f"expected_distance={raw_mounting_summary['expected_distance_mm']:.3f} mm"
            )
        cad_compare = raw_mounting_summary.get("mounting_definition_compare")
        if isinstance(cad_compare, dict):
            print(
                "  CAD compare: "
                f"translation_delta={cad_compare['translation_delta_mm']:.3f} mm  "
                f"rotation_delta={cad_compare['rotation_delta_deg']:.3f} deg"
            )
        joint6_split = raw_mounting_summary.get("joint6_sign_split")
        if isinstance(joint6_split, dict):
            print(
                "  joint6 sign split: "
                f"cluster_delta_t={joint6_split['cluster_translation_delta_mm']:.3f} mm  "
                f"cluster_delta_r={joint6_split['cluster_rotation_delta_deg']:.3f} deg"
            )
        if not bool(args.allow_mounting_sanity_failure) and fixed_gripper_t_target is None:
            raise ValueError(
                "Raw train samples do not behave like a fixed gripper<-target rigid transform. "
                "This usually means the current runtime target TF is not consistent with the "
                "assumed gripper frame / mounting definition. Re-run tcp_vis_mounting_sanity_check "
                "or inspect the live TF chain before trusting identify results. "
                "Pass --allow-mounting-sanity-failure only if you intentionally want the "
                "diagnostic output despite the inconsistency."
            )
        if fixed_gripper_t_target is not None:
            print("  continuing because --fixed-gripper-target-file is set")

    baseline_gripper_t_target = (
        fixed_gripper_t_target.copy()
        if fixed_gripper_t_target is not None
        else _estimate_baseline_gripper_target(train_samples)
    )
    x_best = _optimize(
        samples=train_samples,
        chain=chain,
        active_joints=active_joints,
        origin_xyz_joints=origin_xyz_joints,
        origin_rpy_joints=origin_rpy_joints,
        init_gripper_t_target=baseline_gripper_t_target,
        args=args,
        source_weights=train_source_weights,
        default_source_weight=float(args.default_train_source_weight),
        fixed_gripper_t_target=fixed_gripper_t_target,
    )
    identified_gripper_t_target, joint_offsets_rad, origin_xyz_corr_m, origin_rpy_corr_rad = _unpack_params(
        x_best,
        active_joints,
        origin_xyz_joints,
        origin_rpy_joints,
        fixed_gripper_t_target=fixed_gripper_t_target,
    )
    joint_offsets_deg = {
        name: float(val * 180.0 / math.pi) for name, val in joint_offsets_rad.items()
    }
    origin_xyz_corr_mm = {
        name: [float(x * 1000.0) for x in vec.tolist()]
        for name, vec in origin_xyz_corr_m.items()
    }
    origin_rpy_corr_deg = {
        name: [float(x * 180.0 / math.pi) for x in vec.tolist()]
        for name, vec in origin_rpy_corr_rad.items()
    }

    train_base_rows, train_base_quality = _evaluate_baseline(train_samples, baseline_gripper_t_target)
    grid_base_rows, grid_base_quality = _evaluate_baseline(grid_samples, baseline_gripper_t_target)
    rand_base_rows, rand_base_quality = _evaluate_baseline(random_samples, baseline_gripper_t_target)

    train_id_rows, train_id_quality = _evaluate_identified(
        train_samples, chain, identified_gripper_t_target, joint_offsets_rad, origin_xyz_corr_m, origin_rpy_corr_rad
    )
    grid_id_rows, grid_id_quality = _evaluate_identified(
        grid_samples, chain, identified_gripper_t_target, joint_offsets_rad, origin_xyz_corr_m, origin_rpy_corr_rad
    )
    rand_id_rows, rand_id_quality = _evaluate_identified(
        random_samples, chain, identified_gripper_t_target, joint_offsets_rad, origin_xyz_corr_m, origin_rpy_corr_rad
    )

    payload = {
        "metadata": {
            "created_at": now_iso(),
            "mode": "tcp_full_identify_fit_eval_second_pass",
            "train_file": train_file,
            "grid_test_file": grid_test_file,
            "random_test_file": random_test_file,
            "urdf_file": urdf_file,
            "base_frame": base_frame,
            "gripper_frame": gripper_frame,
            "camera_frame": train_meta.get("camera_frame"),
            "target_frame": train_meta.get("target_frame"),
            "target_tag_family": train_meta.get("target_tag_family"),
            "target_tag_id": train_meta.get("target_tag_id"),
            "tcp_vis_definition": train_meta.get("tcp_vis_definition"),
            "mounting_definition_file": (
                os.path.abspath(os.path.expanduser(mounting_definition_file))
                if mounting_definition_file
                else ""
            ),
            "tcp_task_definition": train_meta.get("tcp_task_definition"),
            "raw_mounting_sanity": raw_mounting_summary,
            "active_joint_names": active_joints,
            "origin_xyz_joint_names": origin_xyz_joints,
            "origin_rpy_joint_names": origin_rpy_joints,
            "chain_joint_names": chain_joint_names,
            "joint_span_deg_train": {k: float(v) for k, v in spans_deg.items()},
            "optimization": {
                "max_joint_offset_deg": float(args.max_joint_offset_deg),
                "joint_offset_prior_std_deg": float(args.joint_offset_prior_std_deg),
                "max_origin_xyz_delta_mm": float(args.max_origin_xyz_delta_mm),
                "origin_xyz_prior_std_mm": float(args.origin_xyz_prior_std_mm),
                "max_origin_rpy_delta_deg": float(args.max_origin_rpy_delta_deg),
                "origin_rpy_prior_std_deg": float(args.origin_rpy_prior_std_deg),
                "translation_sigma_m": float(args.translation_sigma_m),
                "rotation_sigma_deg": float(args.rotation_sigma_deg),
                "restarts": int(args.restarts),
                "seed": int(args.seed),
                "mounting_rigid_translation_threshold_mm": float(args.mounting_rigid_translation_threshold_mm),
                "mounting_rigid_rotation_threshold_deg": float(args.mounting_rigid_rotation_threshold_deg),
                "mounting_axis_radial_threshold_mm": float(args.mounting_axis_radial_threshold_mm),
                "mounting_axis_distance_threshold_mm": float(args.mounting_axis_distance_threshold_mm),
                "mounting_definition_translation_threshold_mm": float(
                    args.mounting_definition_translation_threshold_mm
                ),
                "mounting_definition_rotation_threshold_deg": float(
                    args.mounting_definition_rotation_threshold_deg
                ),
                "default_train_source_weight": float(args.default_train_source_weight),
                "train_source_weights": {k: float(v) for k, v in train_source_weights.items()},
                "fixed_gripper_target_mode": bool(fixed_gripper_t_target is not None),
                "fixed_gripper_target_file": (
                    os.path.abspath(os.path.expanduser(fixed_gripper_target_file))
                    if fixed_gripper_target_file
                    else ""
                ),
            },
        },
        "baseline_fit": {
            "gripper_T_target": transform_matrix_to_dict(baseline_gripper_t_target),
            "source": ("fixed_file" if fixed_gripper_t_target is not None else "train_average"),
        },
        "identified_fit": {
            "gripper_T_target": transform_matrix_to_dict(identified_gripper_t_target),
            "source": ("fixed_file" if fixed_gripper_t_target is not None else "optimized"),
            "estimated_joint_offsets_rad": {k: float(v) for k, v in joint_offsets_rad.items()},
            "estimated_joint_offsets_deg": joint_offsets_deg,
            "estimated_origin_xyz_corrections_m": {
                k: [float(x) for x in vec.tolist()] for k, vec in origin_xyz_corr_m.items()
            },
            "estimated_origin_xyz_corrections_mm": origin_xyz_corr_mm,
            "estimated_origin_rpy_corrections_rad": {
                k: [float(x) for x in vec.tolist()] for k, vec in origin_rpy_corr_rad.items()
            },
            "estimated_origin_rpy_corrections_deg": origin_rpy_corr_deg,
        },
        "dataset_summaries": {
            "train": _dataset_summary(train_samples),
            "grid_test": _dataset_summary(grid_samples),
            "random_test": _dataset_summary(random_samples),
        },
        "evaluations": {
            "train": {
                "baseline": train_base_quality,
                "identified": train_id_quality,
            },
            "grid_test": {
                "baseline": grid_base_quality,
                "identified": grid_id_quality,
            },
            "random_test": {
                "baseline": rand_base_quality,
                "identified": rand_id_quality,
            },
        },
        "per_sample_errors": {
            "train": {
                "baseline": train_base_rows,
                "identified": train_id_rows,
            },
            "grid_test": {
                "baseline": grid_base_rows,
                "identified": grid_id_rows,
            },
            "random_test": {
                "baseline": rand_base_rows,
                "identified": rand_id_rows,
            },
        },
    }

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False)

    def fmt(q: dict) -> str:
        return (
            f"mean_t={q['mean_translation_error_m']*1000.0:7.3f} mm  "
            f"p95_t={q['p95_translation_error_m']*1000.0:7.3f} mm  "
            f"mean_r={q['mean_rotation_error_deg']:6.3f} deg"
        )

    print("")
    print("TCP-full second-pass identification fit/eval summary")
    print(
        "  raw mounting sanity: "
        f"rigid_body_like={mounting_verdict['rigid_body_like']}  "
        f"on_joint6_axis_like={mounting_verdict['on_joint6_axis_like']}  "
        f"mounting_definition_like={mounting_verdict.get('mounting_definition_like')}  "
        f"overall={mounting_verdict['overall_like_fixed_rigid_mounting']}"
    )
    print(
        "  raw mounting consistency: "
        f"mean_t={raw_mounting_summary['pose_to_mean_translation_mean_mm']:.3f} mm  "
        f"mean_r={raw_mounting_summary['pose_to_mean_rotation_mean_deg']:.3f} deg"
    )
    if raw_mounting_summary.get("radial_component_mean_mm") is not None:
        print(
            "  raw axis fit: "
            f"axial_mean={raw_mounting_summary['axial_component_mean_mm']:.3f} mm  "
            f"radial_mean={raw_mounting_summary['radial_component_mean_mm']:.3f} mm  "
            f"expected={raw_mounting_summary['expected_distance_mm']:.3f} mm"
        )
    cad_compare = raw_mounting_summary.get("mounting_definition_compare")
    if isinstance(cad_compare, dict):
        print(
            "  raw CAD compare: "
            f"translation_delta={cad_compare['translation_delta_mm']:.3f} mm  "
            f"rotation_delta={cad_compare['rotation_delta_deg']:.3f} deg"
        )
        print(
            "  raw CAD axial/radial: "
            f"observed=({cad_compare['observed_axial_component_mm']:.3f}, "
            f"{cad_compare['observed_radial_component_mm']:.3f}) mm  "
            f"nominal=({cad_compare['nominal_axial_component_mm']:.3f}, "
            f"{cad_compare['nominal_radial_component_mm']:.3f}) mm"
        )
    joint6_split = raw_mounting_summary.get("joint6_sign_split")
    if isinstance(joint6_split, dict):
        print(
            "  raw joint6 split: "
            f"delta_t={joint6_split['cluster_translation_delta_mm']:.3f} mm  "
            f"delta_r={joint6_split['cluster_rotation_delta_deg']:.3f} deg"
        )
    print(f"  active joints: {active_joints if active_joints else 'none'}")
    if joint_offsets_deg:
        print("  estimated joint offsets (deg):")
        for name in active_joints:
            print(f"    {name}: {joint_offsets_deg[name]:+.4f}")
    if origin_xyz_corr_mm:
        print("  estimated origin xyz corrections (mm):")
        for name in origin_xyz_joints:
            vals = origin_xyz_corr_mm[name]
            print(f"    {name}: [{vals[0]:+.3f}, {vals[1]:+.3f}, {vals[2]:+.3f}]")
    if origin_rpy_corr_deg:
        print("  estimated origin rpy corrections (deg):")
        for name in origin_rpy_joints:
            vals = origin_rpy_corr_deg[name]
            print(f"    {name}: [{vals[0]:+.3f}, {vals[1]:+.3f}, {vals[2]:+.3f}]")
    print("")
    print(f"  train baseline:     {fmt(train_base_quality)}")
    print(f"  train identified:   {fmt(train_id_quality)}")
    print(f"  grid baseline:      {fmt(grid_base_quality)}")
    print(f"  grid identified:    {fmt(grid_id_quality)}")
    print(f"  random baseline:    {fmt(rand_base_quality)}")
    print(f"  random identified:  {fmt(rand_id_quality)}")
    print("")
    print(f"Saved result to {output_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
