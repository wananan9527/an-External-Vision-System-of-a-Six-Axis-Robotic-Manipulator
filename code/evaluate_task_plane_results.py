#!/usr/bin/env python3

from __future__ import annotations

import argparse
import os
import sys
from collections import Counter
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

from handeye_tools.transform_utils import invert_transform, transform_dict_to_matrix  # type: ignore
from tcp_full_identify_fit_eval import (  # type: ignore
    IdentifySample,
    _build_chain,
    _is_movable_joint,
    _load_dataset,
    _rotvec_to_rot,
)
from tcp_full_pose_residual_fit_eval import (  # type: ignore
    fit_rotation_residual_model_fixed,
    fit_translation_residual_model_fixed,
    load_rotation_residual_config,
    load_translation_residual_config,
)
from tcp_full_residual_comp_fit_eval import (  # type: ignore
    build_entries,
    build_feature_vector,
    load_identified_model,
    predict_identified_target,
    predict_rbf,
    standardize_apply,
)
from tcp_full_rotation_residual_fit_eval import build_rotation_entries  # type: ignore


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Evaluate a laser-task dry-run using the current pose-residual stack. "
            "Compares runtime replay, baseline mount, identified-only, and "
            "identified+pose-residual predictions in task-plane coordinates."
        )
    )
    parser.add_argument("--task-file", required=False, default="data/task_level/datasets/dataset_task_validation_current_plane_4pt_replayx3.yaml")
    parser.add_argument("--laser-fit-file", default="data/task_level/model_outputs/model_task_plane_local_fit12_final_strategy.yaml")
    parser.add_argument("--pose-file", default="data/global_model/model_outputs/evaluation_global_models_external_pose42.yaml")
    parser.add_argument("--output-file", default="derived/evaluation_task_validation_fit12_refit.yaml")
    parser.add_argument("--planar-success-threshold-mm", type=float, default=2.0)
    parser.add_argument("--allow-derived-runtime-target", action="store_true", default=False)
    return parser.parse_args()


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def resolve_release_file(path: str, fallback_relative: str) -> str:
    """Use the release-package copy when historical metadata points to a removed path."""
    candidate = os.path.abspath(os.path.expanduser(str(path)))
    if os.path.exists(candidate):
        return candidate
    fallback = os.path.join(RELEASE_ROOT, fallback_relative)
    if os.path.exists(fallback):
        return fallback
    return path


def _resolve_base_t_target(raw: dict, gripper_t_target_ref: np.ndarray | None) -> np.ndarray:
    if "base_T_target_runtime" in raw:
        return transform_dict_to_matrix(raw["base_T_target_runtime"])
    if "base_T_gripper" in raw and gripper_t_target_ref is not None:
        base_t_gripper = transform_dict_to_matrix(raw["base_T_gripper"])
        return base_t_gripper @ gripper_t_target_ref
    raise KeyError("capture row missing base_T_target_runtime and fallback base_T_gripper/gripper_t_target")


def _sample_from_capture(
    raw: dict,
    index: int,
    point_label: str,
    target_xy_mm: list[float],
    gripper_t_target_ref: np.ndarray | None,
    default_source_session_name: str,
) -> tuple[IdentifySample, dict]:
    joints = raw.get("joint_positions_rad")
    if not isinstance(joints, dict):
        raise ValueError("capture row missing joint_positions_rad")
    base_t_target = _resolve_base_t_target(raw, gripper_t_target_ref)
    sample = IdentifySample(
        index=int(index),
        pose_label=str(raw.get("pose_label", point_label)),
        template_label=str(raw.get("template_label", "")),
        target_scale=None if raw.get("target_scale") is None else float(raw.get("target_scale")),
        joint_positions_rad={str(k): float(v) for k, v in joints.items()},
        base_t_gripper_measured=transform_dict_to_matrix(raw["base_T_gripper"]),
        base_t_target_runtime=base_t_target,
        decision_margin=None if raw.get("decision_margin") is None else float(raw.get("decision_margin")),
        camera_tf_age_sec=None if raw.get("camera_target_tf_age_sec_mean") is None else float(raw.get("camera_target_tf_age_sec_mean")),
        source_session_name=str(raw.get("source_session_name", default_source_session_name)),
    )
    aux = {
        "index": int(index),
        "point_label": str(point_label),
        "repeat_index": int(raw.get("repeat_index", 1)),
        "runtime_target_source": (
            "base_T_target_runtime"
            if "base_T_target_runtime" in raw
            else "derived_from_base_T_gripper_identified_gripper_T_target"
        ),
        "target_xy_mm": [float(target_xy_mm[0]), float(target_xy_mm[1])],
        "target_plane_x_mm": float(target_xy_mm[0]),
        "target_plane_y_mm": float(target_xy_mm[1]),
        "decision_margin": raw.get("decision_margin"),
        "camera_tf_age_sec": raw.get("camera_target_tf_age_sec_mean"),
    }
    return sample, aux


def load_task_runtime(
    task_file: str,
    gripper_t_target_ref: np.ndarray | None,
    allow_derived_runtime_target: bool,
) -> tuple[dict, list[IdentifySample], dict[int, dict]]:
    payload = load_yaml(task_file)
    metadata = payload.get("metadata", {})
    default_source_session_name = str(metadata.get("session_name", os.path.basename(task_file)))
    samples = []
    raw_by_index = {}
    raw_samples = payload.get("samples", []) or []
    if raw_samples:
        for idx, raw in enumerate(raw_samples):
            if "base_T_gripper" not in raw:
                continue
            if "base_T_target_runtime" not in raw and not allow_derived_runtime_target:
                continue
            target_xy = [float(raw["target_plane_x_mm"]), float(raw["target_plane_y_mm"])]
            sample, aux = _sample_from_capture(
                raw,
                int(raw.get("index", idx)),
                raw.get("point_label", raw.get("pose_label", f"pt_{idx:03d}")),
                target_xy,
                gripper_t_target_ref,
                default_source_session_name,
            )
            samples.append(sample)
            raw_by_index[int(sample.index)] = aux
    if not samples:
        raise ValueError(f"No valid runtime samples in {task_file}")
    return payload, samples, raw_by_index


def laser_intersection_point(
    base_t_target: np.ndarray,
    laser_origin_t: np.ndarray,
    laser_dir_t: np.ndarray,
    base_t_plane: np.ndarray,
) -> tuple[np.ndarray, float]:
    r = base_t_target[:3, :3]
    t = base_t_target[:3, 3]
    ray_origin = t + r @ laser_origin_t
    ray_dir = r @ laser_dir_t
    plane_origin = base_t_plane[:3, 3]
    plane_normal = base_t_plane[:3, 2]
    denom = float(np.dot(plane_normal, ray_dir))
    if abs(denom) < 1e-9:
        raise RuntimeError("Laser ray nearly parallel to plane.")
    travel = float(np.dot(plane_normal, plane_origin - ray_origin) / denom)
    if not np.isfinite(travel):
        raise RuntimeError("Invalid laser-plane intersection distance.")
    hit = ray_origin + travel * ray_dir
    return hit, travel


def _plane_coords_mm(base_t_plane: np.ndarray, point_base_m: np.ndarray) -> np.ndarray:
    plane_t_base = invert_transform(base_t_plane)
    rel = plane_t_base @ np.array([point_base_m[0], point_base_m[1], point_base_m[2], 1.0], dtype=float)
    return rel[:3] * 1000.0


def _laser_task_metrics(base_t_plane: np.ndarray, point_base_m: np.ndarray, target_xy_mm: tuple[float, float], travel_m: float) -> dict:
    coords_mm = _plane_coords_mm(base_t_plane, point_base_m)
    dx = float(coords_mm[0] - float(target_xy_mm[0]))
    dy = float(coords_mm[1] - float(target_xy_mm[1]))
    planar_error = float(np.hypot(dx, dy))
    return {
        "measured_plane_x_mm": float(coords_mm[0]),
        "measured_plane_y_mm": float(coords_mm[1]),
        "measured_plane_z_mm": float(coords_mm[2]),
        "target_plane_x_mm": float(target_xy_mm[0]),
        "target_plane_y_mm": float(target_xy_mm[1]),
        "plane_dx_mm": dx,
        "plane_dy_mm": dy,
        "plane_dz_mm": float(coords_mm[2]),
        "planar_error_mm": planar_error,
        "normal_offset_mm": float(abs(coords_mm[2])),
        "task_error_3d_mm": planar_error,
        "laser_travel_mm": float(travel_m * 1000.0),
    }


def _quality_from_rows(rows: list[dict], planar_success_threshold_mm: float) -> dict:
    if not rows:
        return {
            "sample_count": 0,
            "point_label_counts": {},
            "mean_planar_error_mm": None,
            "median_planar_error_mm": None,
            "p95_planar_error_mm": None,
            "max_planar_error_mm": None,
            "mean_laser_travel_mm": None,
            "success_count": 0,
            "success_rate_percent": None,
            "planar_success_threshold_mm": float(planar_success_threshold_mm),
        }
    planar = np.array([float(r["planar_error_mm"]) for r in rows], dtype=float)
    travel = np.array([float(r["laser_travel_mm"]) for r in rows], dtype=float)
    success = int(np.sum(planar <= float(planar_success_threshold_mm)))
    return {
        "sample_count": int(len(rows)),
        "point_label_counts": dict(Counter(str(r["point_label"]) for r in rows)),
        "mean_planar_error_mm": float(np.mean(planar)),
        "median_planar_error_mm": float(np.median(planar)),
        "p95_planar_error_mm": float(np.percentile(planar, 95)),
        "max_planar_error_mm": float(np.max(planar)),
        "mean_laser_travel_mm": float(np.mean(travel)),
        "success_count": success,
        "success_rate_percent": float(100.0 * success / len(rows)),
        "planar_success_threshold_mm": float(planar_success_threshold_mm),
    }


def _predict_baseline_target(sample, identified_model: dict) -> np.ndarray:
    return sample.base_t_gripper_measured @ identified_model["baseline_gripper_t_target"]


def _predict_pose_target(
    sample,
    chain,
    identified_model: dict,
    translation_model: dict,
    rotation_model: dict,
    chain_joint_names: list[str],
) -> np.ndarray:
    pred_identified = predict_identified_target(sample, chain, identified_model)
    feature = build_feature_vector(sample, pred_identified, chain_joint_names).reshape(1, -1)

    xs_t = standardize_apply(feature, translation_model["feature_mean"], translation_model["feature_std"])
    delta_t = predict_rbf(translation_model, xs_t).reshape(3)

    xs_r = standardize_apply(feature, rotation_model["feature_mean"], rotation_model["feature_std"])
    delta_rotvec = predict_rbf(rotation_model, xs_r).reshape(3)

    pred_pose = np.array(pred_identified, copy=True)
    pred_pose[:3, 3] = pred_pose[:3, 3] + delta_t
    pred_pose[:3, :3] = pred_pose[:3, :3] @ _rotvec_to_rot(delta_rotvec)
    return pred_pose


def _evaluate_rows(
    stage_name: str,
    samples,
    raw_by_index: dict[int, dict],
    base_t_plane: np.ndarray,
    laser_origin_t: np.ndarray,
    laser_dir_t: np.ndarray,
    predictor,
) -> list[dict]:
    rows = []
    for sample in samples:
        aux = raw_by_index[int(sample.index)]
        pred_target = predictor(sample)
        hit_point, travel = laser_intersection_point(pred_target, laser_origin_t, laser_dir_t, base_t_plane)
        metrics = _laser_task_metrics(base_t_plane, hit_point, tuple(aux["target_xy_mm"]), travel)
        row = {
            "index": int(sample.index),
            "point_label": str(aux["point_label"]),
            "repeat_index": int(aux["repeat_index"]),
            "stage": stage_name,
            "runtime_target_source": aux["runtime_target_source"],
            "decision_margin": sample.decision_margin,
            "camera_tf_age_sec": sample.camera_tf_age_sec,
        }
        row.update(metrics)
        rows.append(row)
    return rows


def main() -> int:
    args = parse_args()
    task_file = os.path.abspath(os.path.expanduser(args.task_file))
    laser_fit_file = os.path.abspath(os.path.expanduser(args.laser_fit_file))
    pose_file = os.path.abspath(os.path.expanduser(args.pose_file))
    output_file = os.path.abspath(os.path.expanduser(args.output_file))

    pose_payload = load_yaml(pose_file)
    pose_meta = pose_payload["metadata"]
    identified_file = resolve_release_file(
        pose_meta["identified_file"],
        "data/global_model/model_outputs/model_geometric_identification_fixedmount.yaml",
    )
    translation_residual_file = resolve_release_file(
        pose_meta["translation_residual_file"],
        "data/global_model/model_outputs/model_translation_residual_rbf.yaml",
    )
    rotation_residual_file = resolve_release_file(
        pose_meta["rotation_residual_file"],
        "data/global_model/model_outputs/model_rotation_residual_rbf.yaml",
    )
    train_file = resolve_release_file(
        pose_meta["train_file"],
        "data/global_model/datasets/dataset_global_train_pnp_unflipped.yaml",
    )

    identified_model = load_identified_model(identified_file)
    translation_cfg = load_translation_residual_config(translation_residual_file)
    rotation_cfg = load_rotation_residual_config(rotation_residual_file)

    train_meta, train_samples = _load_dataset(train_file)
    base_frame = identified_model["metadata"].get("base_frame", train_meta.get("base_frame", "base_link"))
    gripper_frame = identified_model["metadata"].get("gripper_frame", train_meta.get("gripper_frame", "link6"))
    urdf_file = identified_model["metadata"]["urdf_file"]
    chain = [j for j in _build_chain(urdf_file, base_frame, gripper_frame) if _is_movable_joint(j)]
    chain_joint_names = [j.name for j in chain]

    trans_train_entries = build_entries(train_samples, chain, identified_model, chain_joint_names)
    rot_train_entries = build_rotation_entries(train_samples, chain, identified_model, chain_joint_names)
    translation_model = fit_translation_residual_model_fixed(trans_train_entries, translation_cfg)
    rotation_model = fit_rotation_residual_model_fixed(rot_train_entries, rotation_cfg)

    task_payload, task_samples, raw_by_index = load_task_runtime(
        task_file,
        identified_model["gripper_t_target"],
        allow_derived_runtime_target=bool(args.allow_derived_runtime_target),
    )

    laser_payload = load_yaml(laser_fit_file)
    laser_model = laser_payload["laser_plane_model"]
    base_t_plane = transform_dict_to_matrix(laser_model["base_T_plane"])
    laser_origin_t = np.asarray(laser_model["laser_origin_in_tcp_vis_m"], dtype=float)
    laser_dir_t = np.asarray(laser_model["laser_direction_in_tcp_vis_unit"], dtype=float)

    runtime_rows = _evaluate_rows(
        "runtime_replay",
        task_samples,
        raw_by_index,
        base_t_plane,
        laser_origin_t,
        laser_dir_t,
        predictor=lambda s: s.base_t_target_runtime,
    )
    baseline_rows = _evaluate_rows(
        "baseline_model",
        task_samples,
        raw_by_index,
        base_t_plane,
        laser_origin_t,
        laser_dir_t,
        predictor=lambda s: _predict_baseline_target(s, identified_model),
    )
    identified_rows = _evaluate_rows(
        "identified_model",
        task_samples,
        raw_by_index,
        base_t_plane,
        laser_origin_t,
        laser_dir_t,
        predictor=lambda s: predict_identified_target(s, chain, identified_model),
    )
    pose_rows = _evaluate_rows(
        "identified_plus_pose_residual",
        task_samples,
        raw_by_index,
        base_t_plane,
        laser_origin_t,
        laser_dir_t,
        predictor=lambda s: _predict_pose_target(
            s,
            chain,
            identified_model,
            translation_model,
            rotation_model,
            chain_joint_names,
        ),
    )

    payload = {
        "metadata": {
            "created_at": now_iso(),
            "mode": "tcp_full_task_laser_eval_pose_residual",
            "task_file": task_file,
            "laser_fit_file": laser_fit_file,
            "pose_file": pose_file,
            "identified_file": identified_file,
            "translation_residual_file": translation_residual_file,
            "rotation_residual_file": rotation_residual_file,
            "train_file": train_file,
            "base_frame": base_frame,
            "gripper_frame": gripper_frame,
            "camera_frame": pose_meta.get("camera_frame"),
            "target_frame": task_payload.get("metadata", {}).get("target_frame"),
            "planar_success_threshold_mm": float(args.planar_success_threshold_mm),
        },
        "evaluations": {
            "runtime_replay": _quality_from_rows(runtime_rows, args.planar_success_threshold_mm),
            "baseline_model": _quality_from_rows(baseline_rows, args.planar_success_threshold_mm),
            "identified_model": _quality_from_rows(identified_rows, args.planar_success_threshold_mm),
            "identified_plus_pose_residual": _quality_from_rows(pose_rows, args.planar_success_threshold_mm),
        },
        "per_sample_errors": {
            "runtime_replay": runtime_rows,
            "baseline_model": baseline_rows,
            "identified_model": identified_rows,
            "identified_plus_pose_residual": pose_rows,
        },
    }

    with open(output_file, "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False)

    print("TCP-full laser task evaluation summary")
    for stage_name, quality in payload["evaluations"].items():
        print(
            f"  {stage_name}: mean_planar={quality['mean_planar_error_mm']:.3f} mm, "
            f"max_planar={quality['max_planar_error_mm']:.3f} mm, "
            f"success={quality['success_count']}/{quality['sample_count']}"
        )
    print(f"Saved result to {output_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
