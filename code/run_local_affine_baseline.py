#!/usr/bin/env python3

from __future__ import annotations

import argparse
import math
import os
from collections import Counter
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Fit a local-only affine task-plane baseline using runtime task captures. "
            "The baseline directly maps local runtime pose features to task-plane "
            "reference coordinates without using the learned global geometric/residual stack."
        )
    )
    parser.add_argument(
        "--train-file",
        default="data/task_level/datasets/dataset_task_local_calibration_5pt_symmetric.yaml",
    )
    parser.add_argument(
        "--validation-file",
        default="data/task_level/datasets/dataset_task_validation_current_plane_4pt_replayx3.yaml",
    )
    parser.add_argument(
        "--holdout-file",
        default="data/task_level/datasets/dataset_task_holdout_independent_3pt_replayx3.yaml",
    )
    parser.add_argument(
        "--feature-source",
        choices=("target_xyz", "target_xyz_rv", "gripper_xyz", "gripper_xyz_rv"),
        default="target_xyz",
    )
    parser.add_argument("--ridge", type=float, default=1e-6)
    parser.add_argument("--include-taught-captures", action="store_true", default=False)
    parser.add_argument(
        "--output-file",
        default="data/task_level/results/baseline_local_affine_task_mapping.yaml",
    )
    parser.add_argument(
        "--markdown-file",
        default="data/task_level/results/baseline_local_affine_task_mapping.md",
    )
    return parser.parse_args()


def load_yaml(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def quat_xyzw_to_rot(q_xyzw: list[float]) -> np.ndarray:
    x, y, z, w = [float(v) for v in q_xyzw]
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=float,
    )


def rot_to_rotvec(rot: np.ndarray) -> np.ndarray:
    trace = float(np.trace(rot))
    cos_theta = max(-1.0, min(1.0, (trace - 1.0) * 0.5))
    theta = math.acos(cos_theta)
    if theta < 1e-12:
        return np.zeros(3, dtype=float)
    skew_vec = np.array(
        [
            rot[2, 1] - rot[1, 2],
            rot[0, 2] - rot[2, 0],
            rot[1, 0] - rot[0, 1],
        ],
        dtype=float,
    )
    skew_norm = float(np.linalg.norm(skew_vec))
    if skew_norm < 1e-12:
        return np.zeros(3, dtype=float)
    axis = skew_vec / skew_norm
    return axis * theta


def extract_pose_features(transform: dict) -> tuple[np.ndarray, np.ndarray]:
    pos_mm = np.asarray(transform["translation"], dtype=float) * 1000.0
    rot = quat_xyzw_to_rot(transform["rotation_xyzw"])
    rotvec = rot_to_rotvec(rot)
    return pos_mm, rotvec


def append_capture_row(
    rows: list[dict],
    capture: dict,
    target_xy_mm: list[float],
    point_label: str,
    repeat_index: int,
    source: str,
) -> None:
    if "base_T_target_runtime" not in capture or "base_T_gripper" not in capture:
        return
    target_pos_mm, target_rotvec = extract_pose_features(capture["base_T_target_runtime"])
    gripper_pos_mm, gripper_rotvec = extract_pose_features(capture["base_T_gripper"])
    rows.append(
        {
            "point_label": str(point_label),
            "repeat_index": int(repeat_index),
            "source": str(source),
            "target_plane_x_mm": float(target_xy_mm[0]),
            "target_plane_y_mm": float(target_xy_mm[1]),
            "target_pos_mm": target_pos_mm,
            "target_rotvec": target_rotvec,
            "gripper_pos_mm": gripper_pos_mm,
            "gripper_rotvec": gripper_rotvec,
            "decision_margin": capture.get("decision_margin"),
            "camera_tf_age_sec": capture.get("camera_target_tf_age_sec_mean"),
        }
    )


def load_training_rows(path: str, include_taught_captures: bool) -> tuple[dict, list[dict]]:
    payload = load_yaml(path)
    rows: list[dict] = []
    if include_taught_captures:
        for point in payload.get("taught_points", []):
            capture = point.get("taught_capture") or {}
            target_xy_mm = point.get("target_xy_mm")
            if not isinstance(target_xy_mm, (list, tuple)) or len(target_xy_mm) != 2:
                continue
            append_capture_row(
                rows,
                capture,
                [float(target_xy_mm[0]), float(target_xy_mm[1])],
                str(point.get("point_label", "taught_point")),
                0,
                "taught_capture",
            )
    for sample in payload.get("samples", []) or []:
        append_capture_row(
            rows,
            sample,
            [float(sample["target_plane_x_mm"]), float(sample["target_plane_y_mm"])],
            str(sample.get("point_label", sample.get("pose_label", "sample"))),
            int(sample.get("repeat_index", 1)),
            "runtime_sample",
        )
    if not rows:
        raise ValueError(f"No valid training captures found in {path}")
    return payload, rows


def load_eval_rows(path: str) -> tuple[dict, list[dict]]:
    payload = load_yaml(path)
    rows: list[dict] = []
    for sample in payload.get("samples", []) or []:
        append_capture_row(
            rows,
            sample,
            [float(sample["target_plane_x_mm"]), float(sample["target_plane_y_mm"])],
            str(sample.get("point_label", sample.get("pose_label", "sample"))),
            int(sample.get("repeat_index", 1)),
            "runtime_sample",
        )
    if not rows:
        raise ValueError(f"No valid evaluation samples found in {path}")
    return payload, rows


def feature_names(feature_source: str) -> list[str]:
    mapping = {
        "target_xyz": ["bias", "target_x_mm", "target_y_mm", "target_z_mm"],
        "target_xyz_rv": [
            "bias",
            "target_x_mm",
            "target_y_mm",
            "target_z_mm",
            "target_rx_rad",
            "target_ry_rad",
            "target_rz_rad",
        ],
        "gripper_xyz": ["bias", "gripper_x_mm", "gripper_y_mm", "gripper_z_mm"],
        "gripper_xyz_rv": [
            "bias",
            "gripper_x_mm",
            "gripper_y_mm",
            "gripper_z_mm",
            "gripper_rx_rad",
            "gripper_ry_rad",
            "gripper_rz_rad",
        ],
    }
    return mapping[feature_source]


def build_design_matrix(rows: list[dict], feature_source: str) -> tuple[np.ndarray, np.ndarray]:
    x_rows = []
    y_rows = []
    for row in rows:
        if feature_source == "target_xyz":
            feat = np.r_[1.0, row["target_pos_mm"]]
        elif feature_source == "target_xyz_rv":
            feat = np.r_[1.0, row["target_pos_mm"], row["target_rotvec"]]
        elif feature_source == "gripper_xyz":
            feat = np.r_[1.0, row["gripper_pos_mm"]]
        elif feature_source == "gripper_xyz_rv":
            feat = np.r_[1.0, row["gripper_pos_mm"], row["gripper_rotvec"]]
        else:
            raise ValueError(f"Unsupported feature_source: {feature_source}")
        x_rows.append(feat.astype(float))
        y_rows.append(np.array([row["target_plane_x_mm"], row["target_plane_y_mm"]], dtype=float))
    return np.asarray(x_rows, dtype=float), np.asarray(y_rows, dtype=float)


def fit_affine_map(train_rows: list[dict], feature_source: str, ridge: float) -> dict:
    x_train, y_train = build_design_matrix(train_rows, feature_source)
    reg = float(ridge) * np.eye(x_train.shape[1], dtype=float)
    weights = np.linalg.solve(x_train.T @ x_train + reg, x_train.T @ y_train)
    return {
        "feature_source": feature_source,
        "feature_names": feature_names(feature_source),
        "ridge": float(ridge),
        "weights": weights,
    }


def evaluate_rows(rows: list[dict], model: dict, split_name: str, split_label: str, file_path: str) -> dict:
    x_eval, y_true = build_design_matrix(rows, model["feature_source"])
    y_pred = x_eval @ model["weights"]
    per_sample = []
    planar_errors = []
    for idx, row in enumerate(rows):
        pred_x = float(y_pred[idx, 0])
        pred_y = float(y_pred[idx, 1])
        dx = pred_x - float(y_true[idx, 0])
        dy = pred_y - float(y_true[idx, 1])
        planar_error = float(math.hypot(dx, dy))
        planar_errors.append(planar_error)
        per_sample.append(
            {
                "index": int(idx),
                "split": split_name,
                "point_label": row["point_label"],
                "repeat_index": row["repeat_index"],
                "source": row["source"],
                "target_plane_x_mm": float(y_true[idx, 0]),
                "target_plane_y_mm": float(y_true[idx, 1]),
                "predicted_plane_x_mm": pred_x,
                "predicted_plane_y_mm": pred_y,
                "plane_dx_mm": dx,
                "plane_dy_mm": dy,
                "planar_error_mm": planar_error,
                "decision_margin": row.get("decision_margin"),
                "camera_tf_age_sec": row.get("camera_tf_age_sec"),
            }
        )
    arr = np.asarray(planar_errors, dtype=float)
    return {
        "split_name": split_name,
        "split_label": split_label,
        "file": file_path,
        "sample_count": int(len(rows)),
        "point_label_counts": dict(Counter(str(row["point_label"]) for row in rows)),
        "mean_planar_error_mm": float(np.mean(arr)),
        "median_planar_error_mm": float(np.median(arr)),
        "p95_planar_error_mm": float(np.percentile(arr, 95)),
        "max_planar_error_mm": float(np.max(arr)),
        "per_sample_errors": per_sample,
    }


def training_summary(rows: list[dict], file_path: str, include_taught_captures: bool) -> dict:
    return {
        "file": file_path,
        "sample_count": int(len(rows)),
        "point_label_counts": dict(Counter(str(row["point_label"]) for row in rows)),
        "include_taught_captures": bool(include_taught_captures),
    }


def markdown_report(payload: dict) -> str:
    lines = [
        "# Local-Only Affine Task-Plane Baseline",
        "",
        f"- Feature source: `{payload['model']['feature_source']}`",
        f"- Train file: `{payload['training_dataset']['file']}`",
        f"- Train samples used: `{payload['training_dataset']['sample_count']}`",
        f"- Include taught captures: `{payload['training_dataset']['include_taught_captures']}`",
        "",
        "| Evaluation split | Samples | Mean planar error / mm | Max planar error / mm |",
        "| --- | ---: | ---: | ---: |",
    ]
    for split_name in ("current_validation", "independent_holdout"):
        summary = payload["evaluations"][split_name]
        lines.append(
            f"| {summary['split_label']} | {summary['sample_count']} | "
            f"{summary['mean_planar_error_mm']:.3f} | {summary['max_planar_error_mm']:.3f} |"
        )
    return "\n".join(lines) + "\n"


def serialize_model(model: dict) -> dict:
    weights = np.asarray(model["weights"], dtype=float)
    return {
        "feature_source": model["feature_source"],
        "feature_names": list(model["feature_names"]),
        "ridge": float(model["ridge"]),
        "weights_uv": {
            "u": [float(v) for v in weights[:, 0].tolist()],
            "v": [float(v) for v in weights[:, 1].tolist()],
        },
    }


def main() -> int:
    args = parse_args()
    train_file = os.path.abspath(os.path.expanduser(args.train_file))
    validation_file = os.path.abspath(os.path.expanduser(args.validation_file))
    holdout_file = os.path.abspath(os.path.expanduser(args.holdout_file))
    output_file = os.path.abspath(os.path.expanduser(args.output_file))
    markdown_file = os.path.abspath(os.path.expanduser(args.markdown_file))

    _, train_rows = load_training_rows(train_file, include_taught_captures=bool(args.include_taught_captures))
    _, validation_rows = load_eval_rows(validation_file)
    _, holdout_rows = load_eval_rows(holdout_file)

    model = fit_affine_map(train_rows, args.feature_source, float(args.ridge))
    train_fit = evaluate_rows(train_rows, model, "train_fit", "Local training replay set", train_file)
    validation_eval = evaluate_rows(
        validation_rows,
        model,
        "current_validation",
        "Current task-plane validation set",
        validation_file,
    )
    holdout_eval = evaluate_rows(
        holdout_rows,
        model,
        "independent_holdout",
        "Independent task-point holdout set",
        holdout_file,
    )

    payload = {
        "metadata": {
            "created_at": now_iso(),
            "mode": "tcp_full_task_local_affine_baseline",
            "description": (
                "Local-only affine baseline that directly maps runtime local pose features "
                "to task-plane reference coordinates without the learned global prior."
            ),
        },
        "training_dataset": training_summary(
            train_rows,
            train_file,
            include_taught_captures=bool(args.include_taught_captures),
        ),
        "model": serialize_model(model),
        "evaluations": {
            "train_fit": {
                k: v for k, v in train_fit.items() if k != "per_sample_errors"
            },
            "current_validation": {
                k: v for k, v in validation_eval.items() if k != "per_sample_errors"
            },
            "independent_holdout": {
                k: v for k, v in holdout_eval.items() if k != "per_sample_errors"
            },
        },
        "per_sample_errors": {
            "train_fit": train_fit["per_sample_errors"],
            "current_validation": validation_eval["per_sample_errors"],
            "independent_holdout": holdout_eval["per_sample_errors"],
        },
    }

    Path(output_file).parent.mkdir(parents=True, exist_ok=True)
    Path(output_file).write_text(yaml.safe_dump(payload, sort_keys=False), encoding="utf-8")
    Path(markdown_file).write_text(markdown_report(payload), encoding="utf-8")

    print("Local-only affine task-plane baseline summary")
    print(
        f"  train_fit:           mean={payload['evaluations']['train_fit']['mean_planar_error_mm']:.3f} mm, "
        f"max={payload['evaluations']['train_fit']['max_planar_error_mm']:.3f} mm"
    )
    print(
        f"  current_validation:  mean={payload['evaluations']['current_validation']['mean_planar_error_mm']:.3f} mm, "
        f"max={payload['evaluations']['current_validation']['max_planar_error_mm']:.3f} mm"
    )
    print(
        f"  independent_holdout: mean={payload['evaluations']['independent_holdout']['mean_planar_error_mm']:.3f} mm, "
        f"max={payload['evaluations']['independent_holdout']['max_planar_error_mm']:.3f} mm"
    )
    print(f"Saved YAML to {output_file}")
    print(f"Saved Markdown to {markdown_file}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
