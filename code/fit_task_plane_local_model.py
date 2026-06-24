#!/usr/bin/env python3

from __future__ import annotations

import argparse
import math
import os
import sys
from datetime import datetime

import numpy as np
import yaml

RELEASE_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
WORKSPACE_ROOT = os.environ.get("TCP_VIS_WORKSPACE", RELEASE_ROOT)
HANDEYE_TOOLS_ROOT = os.environ.get(
    "HANDEYE_TOOLS_ROOT",
    os.path.dirname(__file__),
)

sys.path.insert(0, WORKSPACE_ROOT)
sys.path.insert(0, HANDEYE_TOOLS_ROOT)

from handeye_tools.transform_utils import transform_dict_to_matrix, transform_matrix_to_dict  # type: ignore
from tcp_full_identify_fit_eval import _rot_to_rotvec, _rotvec_to_rot  # type: ignore
from tcp_full_residual_comp_fit_eval import load_identified_model  # type: ignore


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def parse_float_list(text: str, expected_len: int | None = None) -> list[float]:
    parts = [p for p in str(text).replace(",", " ").split() if p]
    values = [float(p) for p in parts]
    if expected_len is not None and len(values) != expected_len:
        raise ValueError(f"Expected {expected_len} floats, got {len(values)} from: {text}")
    return values


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fit a fixed laser ray relative to TCP_vis together with the task plane pose, "
            "using taught laser-point alignment samples. The operator supplies known plane xy "
            "coordinates for each taught point; this script jointly estimates base_T_plane and "
            "tcp_vis->laser ray geometry."
        )
    )
    parser.add_argument("--calib-file", default="data/task_level/datasets/dataset_task_local_calibration_9pt_combined.yaml")
    parser.add_argument("--output-file", default="derived/model_task_plane_local_fit_refit.yaml")
    parser.add_argument("--identified-file", default="data/global_model/model_outputs/model_geometric_identification_fixedmount.yaml")
    parser.add_argument("--laser-geometry-file", default="data/task_level/model_outputs/model_task_plane_local_fit12_final_strategy.yaml")
    parser.add_argument("--init-laser-origin-mm", default="0 40 0")
    parser.add_argument("--init-laser-direction", default="0 0 1")
    parser.add_argument("--init-range-mm", type=float, default=300.0)
    parser.add_argument("--lock-laser-geometry", action="store_true", default=True)
    parser.add_argument("--allow-laser-geometry-refit", action="store_false", dest="lock_laser_geometry")
    parser.add_argument("--max-iters", type=int, default=60)
    parser.add_argument("--initial-damping", type=float, default=1e-3)
    parser.add_argument("--finite-diff-eps", type=float, default=1e-6)
    return parser.parse_args()


def normalize(vec: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(vec))
    if n < 1e-12:
        raise ValueError("Vector norm too small to normalize.")
    return vec / n


def fit_rigid_transform(src_pts: np.ndarray, dst_pts: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    src_mean = np.mean(src_pts, axis=0)
    dst_mean = np.mean(dst_pts, axis=0)
    src_center = src_pts - src_mean
    dst_center = dst_pts - dst_mean
    h = src_center.T @ dst_center
    u, _, vt = np.linalg.svd(h)
    r = vt.T @ u.T
    if np.linalg.det(r) < 0.0:
        vt[-1, :] *= -1.0
        r = vt.T @ u.T
    t = dst_mean - r @ src_mean
    return r, t


def average_transforms(transforms: list[np.ndarray]) -> np.ndarray:
    if not transforms:
        raise ValueError("No transforms to average.")
    trans = np.mean([t[:3, 3] for t in transforms], axis=0)
    r_sum = np.sum([t[:3, :3] for t in transforms], axis=0)
    u, _, vt = np.linalg.svd(r_sum)
    r = u @ vt
    if np.linalg.det(r) < 0.0:
        u[:, -1] *= -1.0
        r = u @ vt
    out = np.eye(4, dtype=float)
    out[:3, :3] = r
    out[:3, 3] = trans
    return out


def _extract_base_t_target_from_capture(
    capture: dict,
    gripper_t_target_ref: np.ndarray,
) -> tuple[np.ndarray | None, np.ndarray | None, str | None]:
    if not isinstance(capture, dict):
        return None, None, None
    base_t_gripper = transform_dict_to_matrix(capture["base_T_gripper"]) if "base_T_gripper" in capture else None
    if "base_T_target_runtime" in capture:
        return transform_dict_to_matrix(capture["base_T_target_runtime"]), base_t_gripper, "runtime_tf"
    if base_t_gripper is not None:
        return base_t_gripper @ gripper_t_target_ref, base_t_gripper, "identified_gripper_T_target_fallback"
    return None, None, None


def load_taught_points(path: str, identified_file: str) -> tuple[dict, list[dict]]:
    with open(path, "r", encoding="utf-8") as f:
        payload = yaml.safe_load(f)
    taught_points = payload.get("taught_points", [])
    if not taught_points:
        raise ValueError(f"No taught_points in {path}")
    identified_model = load_identified_model(identified_file)
    gripper_t_target_ref = identified_model["gripper_t_target"]
    raw_samples = payload.get("samples", []) or []
    sample_groups: dict[tuple[str, float, float], list[dict]] = {}
    for sample in raw_samples:
        try:
            key = (
                str(sample["point_label"]),
                float(sample["target_plane_x_mm"]),
                float(sample["target_plane_y_mm"]),
            )
        except Exception:
            continue
        sample_groups.setdefault(key, []).append(sample)
    rows = []
    for idx, point in enumerate(taught_points):
        cap = point.get("taught_capture") or {}
        xy = point.get("target_xy_mm")
        if not isinstance(xy, (list, tuple)) or len(xy) != 2:
            continue
        point_label = str(point.get("point_label", f"laser_{idx:03d}"))
        target_x = float(xy[0])
        target_y = float(xy[1])

        candidate_targets: list[np.ndarray] = []
        candidate_grippers: list[np.ndarray] = []
        source_counts: dict[str, int] = {}

        taught_bt, taught_bg, taught_source = _extract_base_t_target_from_capture(cap, gripper_t_target_ref)
        if taught_bt is not None:
            candidate_targets.append(taught_bt)
            if taught_bg is not None:
                candidate_grippers.append(taught_bg)
            source_counts[taught_source or "unknown"] = source_counts.get(taught_source or "unknown", 0) + 1

        for sample in sample_groups.get((point_label, target_x, target_y), []):
            sample_bt, sample_bg, sample_source = _extract_base_t_target_from_capture(sample, gripper_t_target_ref)
            if sample_bt is None:
                continue
            candidate_targets.append(sample_bt)
            if sample_bg is not None:
                candidate_grippers.append(sample_bg)
            source_counts[sample_source or "unknown"] = source_counts.get(sample_source or "unknown", 0) + 1

        if not candidate_targets:
            continue
        base_t_target = average_transforms(candidate_targets)
        base_t_gripper = average_transforms(candidate_grippers) if candidate_grippers else None
        rows.append(
            {
                "index": idx,
                "point_label": point_label,
                "target_xy_mm": [target_x, target_y],
                "base_t_target": base_t_target,
                "base_t_gripper": base_t_gripper,
                "base_t_target_source": "averaged_repeats" if len(candidate_targets) > 1 else (taught_source or "unknown"),
                "base_t_target_source_counts": source_counts,
                "capture_count_used": int(len(candidate_targets)),
                "decision_margin": cap.get("decision_margin"),
                "camera_tf_age_sec": cap.get("camera_target_tf_age_sec_mean"),
            }
        )
    return payload, rows


def average_measured_gripper_t_target(samples: list[dict]) -> np.ndarray | None:
    transforms = []
    for sample in samples:
        bg = sample.get("base_t_gripper")
        bt = sample.get("base_t_target")
        if bg is None or bt is None:
            continue
        transforms.append(np.linalg.inv(bg) @ bt)
    if not transforms:
        return None
    return average_transforms(transforms)


def load_initial_laser_geometry(
    identified_file: str,
    laser_geometry_file: str,
    init_laser_origin_mm: str,
    init_laser_direction: str,
    measured_gripper_t_target: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, dict]:
    if not laser_geometry_file:
        return (
            np.asarray(parse_float_list(init_laser_origin_mm, expected_len=3), dtype=float) / 1000.0,
            normalize(np.asarray(parse_float_list(init_laser_direction, expected_len=3), dtype=float)),
            {
                "source": "cli_args",
                "reference_frame": "tcp_vis",
                "origin_mm": parse_float_list(init_laser_origin_mm, expected_len=3),
                "direction": parse_float_list(init_laser_direction, expected_len=3),
            },
        )

    with open(laser_geometry_file, "r", encoding="utf-8") as f:
        payload = yaml.safe_load(f)
    if not isinstance(payload, dict):
        raise ValueError(f"Invalid laser geometry file: {laser_geometry_file}")

    if "laser_origin_tcp_vis_mm" in payload and "laser_direction_tcp_vis" in payload:
        origin_t = np.asarray(payload["laser_origin_tcp_vis_mm"], dtype=float) / 1000.0
        dir_t = normalize(np.asarray(payload["laser_direction_tcp_vis"], dtype=float))
        return (
            origin_t,
            dir_t,
            {
                "source": os.path.abspath(laser_geometry_file),
                "reference_frame": "tcp_vis",
                "origin_mm": [float(v) for v in (origin_t * 1000.0).tolist()],
                "direction": [float(v) for v in dir_t.tolist()],
            },
        )

    if "laser_origin_link6_mm" in payload and "laser_direction_link6" in payload:
        identified_model = load_identified_model(identified_file)
        gripper_t_target = measured_gripper_t_target if measured_gripper_t_target is not None else identified_model["gripper_t_target"]
        target_t_gripper = np.linalg.inv(gripper_t_target)
        rot_tg = target_t_gripper[:3, :3]
        trans_tg = target_t_gripper[:3, 3]
        origin_g = np.asarray(payload["laser_origin_link6_mm"], dtype=float) / 1000.0
        dir_g = normalize(np.asarray(payload["laser_direction_link6"], dtype=float))
        origin_t = rot_tg @ origin_g + trans_tg
        dir_t = normalize(rot_tg @ dir_g)
        return (
            origin_t,
            dir_t,
            {
                "source": os.path.abspath(laser_geometry_file),
                "reference_frame": "link6",
                "conversion_gripper_t_target_source": "measured_from_calib_session" if measured_gripper_t_target is not None else "identified_model",
                "origin_link6_mm": [float(v) for v in (origin_g * 1000.0).tolist()],
                "direction_link6": [float(v) for v in dir_g.tolist()],
                "converted_origin_tcp_vis_mm": [float(v) for v in (origin_t * 1000.0).tolist()],
                "converted_direction_tcp_vis": [float(v) for v in dir_t.tolist()],
            },
        )

    raise ValueError(
        f"Laser geometry file {laser_geometry_file} must contain either "
        "'laser_origin_tcp_vis_mm' + 'laser_direction_tcp_vis' or "
        "'laser_origin_link6_mm' + 'laser_direction_link6'."
    )


def initial_plane_from_rough_hits(samples: list[dict], laser_origin_t: np.ndarray, laser_dir_t: np.ndarray, range_m: float):
    src = []
    dst = []
    for sample in samples:
        xy = sample["target_xy_mm"]
        src.append([float(xy[0]) / 1000.0, float(xy[1]) / 1000.0, 0.0])
        base_t_target = sample["base_t_target"]
        r = base_t_target[:3, :3]
        t = base_t_target[:3, 3]
        rough_hit = t + r @ (laser_origin_t + range_m * laser_dir_t)
        dst.append(rough_hit.tolist())
    src_arr = np.asarray(src, dtype=float)
    dst_arr = np.asarray(dst, dtype=float)
    r_plane, t_plane = fit_rigid_transform(src_arr, dst_arr)
    return r_plane, t_plane


def fit_line_in_target_frame(samples: list[dict], r_plane: np.ndarray, t_plane: np.ndarray, direction_hint_t: np.ndarray):
    pts_target = []
    for sample in samples:
        xy = sample["target_xy_mm"]
        plane_pt = t_plane + r_plane @ np.array([float(xy[0]) / 1000.0, float(xy[1]) / 1000.0, 0.0], dtype=float)
        base_t_target = sample["base_t_target"]
        r = base_t_target[:3, :3]
        t = base_t_target[:3, 3]
        pt_target = r.T @ (plane_pt - t)
        pts_target.append(pt_target)
    pts = np.asarray(pts_target, dtype=float)
    origin = np.mean(pts, axis=0)
    _, _, vt = np.linalg.svd(pts - origin, full_matrices=False)
    direction = normalize(vt[0])
    if float(np.dot(direction, direction_hint_t)) < 0.0:
        direction = -direction
    ranges = [float(np.dot(pt - origin, direction)) for pt in pts]
    return origin, direction, ranges


def pack_params(t_plane: np.ndarray, r_plane: np.ndarray, laser_origin_t: np.ndarray, laser_dir_t: np.ndarray, ranges: list[float]) -> np.ndarray:
    x = np.zeros(12 + len(ranges), dtype=float)
    x[0:3] = t_plane
    x[3:6] = _rot_to_rotvec(r_plane)
    x[6:9] = laser_origin_t
    x[9:12] = laser_dir_t
    x[12:] = np.asarray(ranges, dtype=float)
    return x


def unpack_params(x: np.ndarray, sample_count: int):
    if x.shape[0] != 12 + sample_count:
        raise ValueError("Parameter length mismatch.")
    t_plane = x[0:3]
    r_plane = _rotvec_to_rot(x[3:6])
    laser_origin_t = x[6:9]
    laser_dir_t = normalize(x[9:12])
    ranges = x[12:]
    return t_plane, r_plane, laser_origin_t, laser_dir_t, ranges


def residual_vector(x: np.ndarray, samples: list[dict]) -> np.ndarray:
    t_plane, r_plane, laser_origin_t, laser_dir_t, ranges = unpack_params(x, len(samples))
    residuals = []
    for i, sample in enumerate(samples):
        xy = sample["target_xy_mm"]
        plane_pt = t_plane + r_plane @ np.array([float(xy[0]) / 1000.0, float(xy[1]) / 1000.0, 0.0], dtype=float)
        base_t_target = sample["base_t_target"]
        r = base_t_target[:3, :3]
        t = base_t_target[:3, 3]
        hit_pt = t + r @ (laser_origin_t + float(ranges[i]) * laser_dir_t)
        residuals.extend((plane_pt - hit_pt).tolist())
    return np.asarray(residuals, dtype=float)


def pack_params_plane_only(t_plane: np.ndarray, r_plane: np.ndarray, ranges: list[float]) -> np.ndarray:
    x = np.zeros(6 + len(ranges), dtype=float)
    x[0:3] = t_plane
    x[3:6] = _rot_to_rotvec(r_plane)
    x[6:] = np.asarray(ranges, dtype=float)
    return x


def unpack_params_plane_only(x: np.ndarray, sample_count: int):
    if x.shape[0] != 6 + sample_count:
        raise ValueError("Plane-only parameter length mismatch.")
    t_plane = x[0:3]
    r_plane = _rotvec_to_rot(x[3:6])
    ranges = x[6:]
    return t_plane, r_plane, ranges


def residual_vector_plane_only(
    x: np.ndarray,
    samples: list[dict],
    laser_origin_t: np.ndarray,
    laser_dir_t: np.ndarray,
) -> np.ndarray:
    t_plane, r_plane, ranges = unpack_params_plane_only(x, len(samples))
    residuals = []
    for i, sample in enumerate(samples):
        xy = sample["target_xy_mm"]
        plane_pt = t_plane + r_plane @ np.array([float(xy[0]) / 1000.0, float(xy[1]) / 1000.0, 0.0], dtype=float)
        base_t_target = sample["base_t_target"]
        r = base_t_target[:3, :3]
        t = base_t_target[:3, 3]
        hit_pt = t + r @ (laser_origin_t + float(ranges[i]) * laser_dir_t)
        residuals.extend((plane_pt - hit_pt).tolist())
    return np.asarray(residuals, dtype=float)


def finite_diff_jacobian_plane_only(
    x: np.ndarray,
    samples: list[dict],
    laser_origin_t: np.ndarray,
    laser_dir_t: np.ndarray,
    eps_scale: float,
) -> np.ndarray:
    base = residual_vector_plane_only(x, samples, laser_origin_t, laser_dir_t)
    j = np.zeros((base.shape[0], x.shape[0]), dtype=float)
    for col in range(x.shape[0]):
        step = eps_scale * (1.0 + abs(float(x[col])))
        xp = np.array(x, copy=True)
        xp[col] += step
        rp = residual_vector_plane_only(xp, samples, laser_origin_t, laser_dir_t)
        j[:, col] = (rp - base) / step
    return j


def optimize_plane_only(
    x0: np.ndarray,
    samples: list[dict],
    laser_origin_t: np.ndarray,
    laser_dir_t: np.ndarray,
    max_iters: int,
    damping: float,
    eps_scale: float,
) -> tuple[np.ndarray, dict]:
    x = np.array(x0, copy=True)
    lam = float(damping)
    best_cost = None
    accepted_steps = 0
    for _ in range(max(1, int(max_iters))):
        r = residual_vector_plane_only(x, samples, laser_origin_t, laser_dir_t)
        cost = 0.5 * float(r @ r)
        if best_cost is None:
            best_cost = cost
        j = finite_diff_jacobian_plane_only(x, samples, laser_origin_t, laser_dir_t, eps_scale)
        h = j.T @ j
        g = j.T @ r
        step = np.linalg.solve(h + lam * np.eye(h.shape[0], dtype=float), -g)
        if not np.all(np.isfinite(step)):
            break
        x_candidate = x + step
        r_candidate = residual_vector_plane_only(x_candidate, samples, laser_origin_t, laser_dir_t)
        cost_candidate = 0.5 * float(r_candidate @ r_candidate)
        if cost_candidate < cost:
            x = x_candidate
            best_cost = cost_candidate
            lam = max(1e-8, lam * 0.5)
            accepted_steps += 1
            if float(np.linalg.norm(step)) < 1e-8:
                break
        else:
            lam = min(1e6, lam * 3.0)
    return x, {"final_cost": float(best_cost if best_cost is not None else 0.0), "accepted_steps": int(accepted_steps), "final_damping": float(lam)}


def finite_diff_jacobian(x: np.ndarray, samples: list[dict], eps_scale: float) -> np.ndarray:
    base = residual_vector(x, samples)
    j = np.zeros((base.shape[0], x.shape[0]), dtype=float)
    for col in range(x.shape[0]):
        step = eps_scale * (1.0 + abs(float(x[col])))
        xp = np.array(x, copy=True)
        xp[col] += step
        rp = residual_vector(xp, samples)
        j[:, col] = (rp - base) / step
    return j


def optimize_bundle(x0: np.ndarray, samples: list[dict], max_iters: int, damping: float, eps_scale: float) -> tuple[np.ndarray, dict]:
    x = np.array(x0, copy=True)
    lam = float(damping)
    best_cost = None
    accepted_steps = 0
    for _ in range(max(1, int(max_iters))):
        r = residual_vector(x, samples)
        cost = 0.5 * float(r @ r)
        if best_cost is None:
            best_cost = cost
        j = finite_diff_jacobian(x, samples, eps_scale)
        h = j.T @ j
        g = j.T @ r
        step = np.linalg.solve(h + lam * np.eye(h.shape[0], dtype=float), -g)
        if not np.all(np.isfinite(step)):
            break
        x_candidate = x + step
        r_candidate = residual_vector(x_candidate, samples)
        cost_candidate = 0.5 * float(r_candidate @ r_candidate)
        if cost_candidate < cost:
            x = x_candidate
            best_cost = cost_candidate
            lam = max(1e-8, lam * 0.5)
            accepted_steps += 1
            if float(np.linalg.norm(step)) < 1e-8:
                break
        else:
            lam = min(1e6, lam * 3.0)
    return x, {"final_cost": float(best_cost if best_cost is not None else 0.0), "accepted_steps": int(accepted_steps), "final_damping": float(lam)}


def point_rows_from_solution(
    samples: list[dict],
    x_opt: np.ndarray,
    laser_origin_t_fixed: np.ndarray | None = None,
    laser_dir_t_fixed: np.ndarray | None = None,
) -> tuple[list[dict], dict]:
    if laser_origin_t_fixed is None or laser_dir_t_fixed is None:
        t_plane, r_plane, laser_origin_t, laser_dir_t, ranges = unpack_params(x_opt, len(samples))
    else:
        t_plane, r_plane, ranges = unpack_params_plane_only(x_opt, len(samples))
        laser_origin_t = np.asarray(laser_origin_t_fixed, dtype=float)
        laser_dir_t = normalize(np.asarray(laser_dir_t_fixed, dtype=float))
    rows = []
    errs = []
    for i, sample in enumerate(samples):
        xy = sample["target_xy_mm"]
        plane_pt = t_plane + r_plane @ np.array([float(xy[0]) / 1000.0, float(xy[1]) / 1000.0, 0.0], dtype=float)
        base_t_target = sample["base_t_target"]
        r = base_t_target[:3, :3]
        t = base_t_target[:3, 3]
        hit_pt = t + r @ (laser_origin_t + float(ranges[i]) * laser_dir_t)
        err_mm = float(np.linalg.norm(plane_pt - hit_pt) * 1000.0)
        errs.append(err_mm)
        rows.append(
            {
                "index": int(sample["index"]),
                "point_label": sample["point_label"],
                "target_plane_x_mm": float(xy[0]),
                "target_plane_y_mm": float(xy[1]),
                "fitted_plane_point_base_m": [float(v) for v in plane_pt.tolist()],
                "fitted_hit_point_base_m": [float(v) for v in hit_pt.tolist()],
                "fit_residual_mm": err_mm,
                "fitted_laser_range_m": float(ranges[i]),
                "decision_margin": sample.get("decision_margin"),
                "camera_tf_age_sec": sample.get("camera_tf_age_sec"),
            }
        )
    arr = np.asarray(errs, dtype=float)
    summary = {
        "sample_count": int(len(rows)),
        "mean_fit_residual_mm": float(np.mean(arr)),
        "median_fit_residual_mm": float(np.median(arr)),
        "p95_fit_residual_mm": float(np.percentile(arr, 95)),
        "max_fit_residual_mm": float(np.max(arr)),
    }
    return rows, summary


def main() -> int:
    args = parse_args()
    calib_file = os.path.abspath(os.path.expanduser(args.calib_file))
    output_file = os.path.abspath(os.path.expanduser(args.output_file))
    identified_file = os.path.abspath(os.path.expanduser(args.identified_file))
    laser_geometry_file = os.path.abspath(os.path.expanduser(args.laser_geometry_file)) if args.laser_geometry_file else ""

    payload, samples = load_taught_points(calib_file, identified_file)
    min_points = 3 if bool(args.lock_laser_geometry) else 4
    if len(samples) < min_points:
        raise ValueError(
            f"Need at least {min_points} valid taught laser points to fit the requested model "
            f"(lock_laser_geometry={bool(args.lock_laser_geometry)})."
        )
    measured_gripper_t_target = average_measured_gripper_t_target(samples)
    init_laser_origin_t, init_laser_dir_t, geometry_source = load_initial_laser_geometry(
        identified_file,
        laser_geometry_file,
        args.init_laser_origin_mm,
        args.init_laser_direction,
        measured_gripper_t_target=measured_gripper_t_target,
    )
    init_range_m = float(args.init_range_mm) / 1000.0

    r_plane0, t_plane0 = initial_plane_from_rough_hits(samples, init_laser_origin_t, init_laser_dir_t, init_range_m)
    laser_origin0, laser_dir0, range0 = fit_line_in_target_frame(samples, r_plane0, t_plane0, init_laser_dir_t)
    if args.lock_laser_geometry:
        x0 = pack_params_plane_only(t_plane0, r_plane0, range0)
        x_opt, opt_info = optimize_plane_only(
            x0,
            samples,
            init_laser_origin_t,
            init_laser_dir_t,
            max_iters=int(args.max_iters),
            damping=float(args.initial_damping),
            eps_scale=float(args.finite_diff_eps),
        )
        t_plane, r_plane, _ = unpack_params_plane_only(x_opt, len(samples))
        laser_origin_t = np.array(init_laser_origin_t, copy=True)
        laser_dir_t = np.array(init_laser_dir_t, copy=True)
    else:
        x0 = pack_params(t_plane0, r_plane0, laser_origin0, laser_dir0, range0)
        x_opt, opt_info = optimize_bundle(
            x0,
            samples,
            max_iters=int(args.max_iters),
            damping=float(args.initial_damping),
            eps_scale=float(args.finite_diff_eps),
        )
        t_plane, r_plane, laser_origin_t, laser_dir_t, _ = unpack_params(x_opt, len(samples))
    base_t_plane = np.eye(4, dtype=float)
    base_t_plane[:3, :3] = r_plane
    base_t_plane[:3, 3] = t_plane
    point_rows, fit_summary = point_rows_from_solution(
        samples,
        x_opt,
        laser_origin_t_fixed=laser_origin_t if args.lock_laser_geometry else None,
        laser_dir_t_fixed=laser_dir_t if args.lock_laser_geometry else None,
    )

    out = {
        "metadata": {
            "created_at": now_iso(),
            "mode": "tcp_full_laser_ray_fit",
            "calib_file": calib_file,
            "identified_file": identified_file,
            "session_name": payload.get("metadata", {}).get("session_name"),
            "base_frame": payload.get("metadata", {}).get("base_frame", "base_link"),
            "target_frame": payload.get("metadata", {}).get("target_frame", "tag36h11:0"),
            "camera_frame": payload.get("metadata", {}).get("camera_frame"),
            "gripper_frame": payload.get("metadata", {}).get("gripper_frame"),
            "laser_geometry_source": geometry_source,
            "init_laser_origin_tcp_vis_mm": [float(v) for v in (init_laser_origin_t * 1000.0).tolist()],
            "init_laser_direction_tcp_vis": [float(v) for v in init_laser_dir_t.tolist()],
            "init_range_mm": float(args.init_range_mm),
            "optimizer": {
                "max_iters": int(args.max_iters),
                "initial_damping": float(args.initial_damping),
                "finite_diff_eps": float(args.finite_diff_eps),
                "lock_laser_geometry": bool(args.lock_laser_geometry),
                **opt_info,
            },
        },
        "laser_plane_model": {
            "base_T_plane": transform_matrix_to_dict(base_t_plane),
            "laser_origin_in_tcp_vis_m": [float(v) for v in laser_origin_t.tolist()],
            "laser_direction_in_tcp_vis_unit": [float(v) for v in laser_dir_t.tolist()],
        },
        "fit_summary": fit_summary,
        "per_point_fit": point_rows,
    }

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        yaml.safe_dump(out, f, sort_keys=False)

    print("")
    print("TCP-full laser ray fit summary")
    print(f"  sample_count: {fit_summary['sample_count']}")
    print(f"  mean_fit_residual: {fit_summary['mean_fit_residual_mm']:.3f} mm")
    print(f"  p95_fit_residual:  {fit_summary['p95_fit_residual_mm']:.3f} mm")
    print(f"  max_fit_residual:  {fit_summary['max_fit_residual_mm']:.3f} mm")
    print(f"Saved result to {output_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
