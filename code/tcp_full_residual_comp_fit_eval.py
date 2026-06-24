#!/usr/bin/env python3

import argparse
import math
import os
import sys
from datetime import datetime

import cv2
import numpy as np
import yaml

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
RELEASE_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
sys.path.insert(0, SCRIPT_DIR)
from tcp_full_identify_fit_eval import (  # type: ignore
    _build_chain,
    _evaluate_baseline,
    _fk,
    _is_movable_joint,
    _load_dataset,
    _quality_from_errors,
)
from handeye_tools.transform_utils import (  # type: ignore
    invert_transform,
    rotation_matrix_angle_deg,
    transform_dict_to_matrix,
    transform_matrix_to_dict,
)


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def resolve_released_metadata_path(path: str | None, fallback_relative: str) -> str | None:
    """Resolve sanitized historical paths to files shipped in this release."""
    if path:
        candidate = os.path.abspath(os.path.expanduser(str(path)))
        if os.path.exists(candidate):
            return candidate
    fallback = os.path.join(RELEASE_ROOT, fallback_relative)
    if os.path.exists(fallback):
        return fallback
    return path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "High-tier TCP-full residual compensation fit/eval on top of second-pass "
            "identification. Trains a translation residual regressor on the TCP-full "
            "train set and evaluates identified vs identified+residual on TCP-full "
            "grid/random test sets."
        )
    )
    parser.add_argument("--identified-file", default=os.path.join(RELEASE_ROOT, "data/global_model/model_outputs/model_geometric_identification_fixedmount.yaml"))
    parser.add_argument("--train-file", default=os.path.join(RELEASE_ROOT, "data/global_model/datasets/dataset_global_train_pnp_unflipped.yaml"))
    parser.add_argument("--grid-test-file", default=os.path.join(RELEASE_ROOT, "data/global_model/datasets/dataset_global_grid_test_pnp_unflipped.yaml"))
    parser.add_argument("--random-test-file", default=os.path.join(RELEASE_ROOT, "data/global_model/datasets/dataset_global_random_test_pnp_unflipped.yaml"))
    parser.add_argument("--output-file", default=os.path.join(RELEASE_ROOT, "derived/model_translation_residual_refit.yaml"))
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--lambda-grid", default="1e-4,1e-3,1e-2,1e-1")
    parser.add_argument("--scale-factor-grid", default="0.5,1.0,1.5,2.0")
    return parser.parse_args()


def parse_float_list(text: str) -> list[float]:
    return [float(x.strip()) for x in str(text).split(",") if x.strip()]


def rot_to_rotvec(rotation: np.ndarray) -> np.ndarray:
    vec, _ = cv2.Rodrigues(np.asarray(rotation, dtype=float).reshape(3, 3))
    return vec.reshape(3)


def pairwise_sqdist(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    aa = np.sum(a * a, axis=1, keepdims=True)
    bb = np.sum(b * b, axis=1, keepdims=True).T
    d2 = aa + bb - 2.0 * (a @ b.T)
    return np.maximum(d2, 0.0)


def standardize_fit(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    mean = np.mean(x, axis=0)
    std = np.std(x, axis=0)
    std = np.where(std < 1e-9, 1.0, std)
    return mean, std


def standardize_apply(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (x - mean) / std


def median_pairwise_distance(x: np.ndarray) -> float:
    if x.shape[0] < 2:
        return 1.0
    d2 = pairwise_sqdist(x, x)
    vals = d2[np.triu_indices(x.shape[0], k=1)]
    vals = vals[vals > 1e-12]
    if vals.size == 0:
        return 1.0
    return float(math.sqrt(float(np.median(vals))))


def fit_rbf_ridge(x_train: np.ndarray, y_train: np.ndarray, length_scale: float, lam: float) -> dict:
    d2 = pairwise_sqdist(x_train, x_train)
    ls2 = max(1e-12, float(length_scale) ** 2)
    k = np.exp(-0.5 * d2 / ls2)
    n = x_train.shape[0]
    alpha = np.linalg.solve(k + float(lam) * np.eye(n, dtype=float), y_train)
    return {
        "x_train": x_train,
        "alpha": alpha,
        "length_scale": float(length_scale),
        "lambda": float(lam),
    }


def predict_rbf(model: dict, x_query: np.ndarray) -> np.ndarray:
    x_train = model["x_train"]
    alpha = model["alpha"]
    length_scale = float(model["length_scale"])
    d2 = pairwise_sqdist(np.asarray(x_query, dtype=float), x_train)
    k = np.exp(-0.5 * d2 / max(1e-12, length_scale * length_scale))
    return k @ alpha


def load_identified_model(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        payload = yaml.safe_load(f)
    metadata = dict(payload["metadata"])
    metadata["urdf_file"] = resolve_released_metadata_path(
        metadata.get("urdf_file"),
        "data/global_model/metadata/robot_urdf_model.urdf",
    )
    fit = payload["identified_fit"]
    return {
        "metadata": metadata,
        "gripper_t_target": transform_dict_to_matrix(fit["gripper_T_target"]),
        "joint_offsets_rad": {
            str(k): float(v) for k, v in fit.get("estimated_joint_offsets_rad", {}).items()
        },
        "origin_xyz_corr_m": {
            str(k): np.array(v, dtype=float)
            for k, v in fit.get("estimated_origin_xyz_corrections_m", {}).items()
        },
        "origin_rpy_corr_rad": {
            str(k): np.array(v, dtype=float)
            for k, v in fit.get("estimated_origin_rpy_corrections_rad", {}).items()
        },
        "baseline_gripper_t_target": transform_dict_to_matrix(payload["baseline_fit"]["gripper_T_target"]),
        "baseline_evaluations": payload.get("evaluations", {}),
    }


def predict_identified_target(sample, chain, model: dict) -> np.ndarray:
    base_t_gripper = _fk(
        chain,
        sample.joint_positions_rad,
        model["joint_offsets_rad"],
        model["origin_xyz_corr_m"],
        model["origin_rpy_corr_rad"],
    )
    return base_t_gripper @ model["gripper_t_target"]


def build_feature_vector(sample, pred_target: np.ndarray, chain_joint_names: list[str]) -> np.ndarray:
    trans = pred_target[:3, 3]
    rotvec = rot_to_rotvec(pred_target[:3, :3])
    joints = np.array([sample.joint_positions_rad[name] for name in chain_joint_names], dtype=float)
    return np.concatenate([trans, rotvec, joints], axis=0)


def build_entries(samples, chain, model: dict, chain_joint_names: list[str]) -> list[dict]:
    entries = []
    for sample in samples:
        pred_target = predict_identified_target(sample, chain, model)
        residual_translation = sample.base_t_target_runtime[:3, 3] - pred_target[:3, 3]
        entries.append(
            {
                "sample": sample,
                "pred_target": pred_target,
                "feature": build_feature_vector(sample, pred_target, chain_joint_names),
                "residual_translation": residual_translation,
            }
        )
    return entries


def cv_select_hparams(entries: list[dict], lambda_grid: list[float], scale_factor_grid: list[float], folds: int) -> dict:
    x = np.array([e["feature"] for e in entries], dtype=float)
    y = np.array([e["residual_translation"] for e in entries], dtype=float)
    n = x.shape[0]
    folds = max(2, min(int(folds), n))
    fold_indices = [[] for _ in range(folds)]
    for idx in range(n):
        fold_indices[idx % folds].append(idx)

    best = None
    for lam in lambda_grid:
        for scale_factor in scale_factor_grid:
            fold_scores = []
            for fold_id in range(folds):
                val_idx = np.array(fold_indices[fold_id], dtype=int)
                train_idx = np.array(
                    [i for i in range(n) if i not in set(val_idx.tolist())], dtype=int
                )
                x_train = x[train_idx]
                y_train = y[train_idx]
                x_val = x[val_idx]
                y_val = y[val_idx]

                mean, std = standardize_fit(x_train)
                xs_train = standardize_apply(x_train, mean, std)
                xs_val = standardize_apply(x_val, mean, std)
                base_ls = median_pairwise_distance(xs_train)
                length_scale = max(1e-6, base_ls * float(scale_factor))
                model = fit_rbf_ridge(xs_train, y_train, length_scale=length_scale, lam=float(lam))
                y_pred = predict_rbf(model, xs_val)
                err = y_val - y_pred
                score = float(np.mean(np.linalg.norm(err, axis=1)))
                fold_scores.append(score)

            mean_score = float(np.mean(fold_scores))
            candidate = {
                "lambda": float(lam),
                "scale_factor": float(scale_factor),
                "cv_translation_residual_rmse_m": mean_score,
            }
            if best is None or mean_score < best["cv_translation_residual_rmse_m"]:
                best = candidate
    assert best is not None
    return best


def fit_residual_model(train_entries: list[dict], lambda_grid: list[float], scale_factor_grid: list[float], folds: int) -> dict:
    best = cv_select_hparams(train_entries, lambda_grid, scale_factor_grid, folds)
    x = np.array([e["feature"] for e in train_entries], dtype=float)
    y = np.array([e["residual_translation"] for e in train_entries], dtype=float)
    mean, std = standardize_fit(x)
    xs = standardize_apply(x, mean, std)
    base_ls = median_pairwise_distance(xs)
    length_scale = max(1e-6, base_ls * float(best["scale_factor"]))
    model = fit_rbf_ridge(xs, y, length_scale=length_scale, lam=float(best["lambda"]))
    model["feature_mean"] = mean
    model["feature_std"] = std
    model["cv"] = best
    return model


def evaluate_identified_with_residual(samples, chain, identified_model: dict, residual_model: dict, chain_joint_names: list[str]) -> tuple[list[dict], dict]:
    rows = []
    for sample in samples:
        pred_identified = predict_identified_target(sample, chain, identified_model)
        feature = build_feature_vector(sample, pred_identified, chain_joint_names).reshape(1, -1)
        xs = standardize_apply(feature, residual_model["feature_mean"], residual_model["feature_std"])
        delta_t = predict_rbf(residual_model, xs).reshape(3)
        pred_comp = np.array(pred_identified, copy=True)
        pred_comp[:3, 3] = pred_comp[:3, 3] + delta_t
        err = invert_transform(pred_comp) @ sample.base_t_target_runtime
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
                "predicted_residual_tx_m": float(delta_t[0]),
                "predicted_residual_ty_m": float(delta_t[1]),
                "predicted_residual_tz_m": float(delta_t[2]),
            }
        )
    return rows, _quality_from_errors(rows)


def main() -> int:
    args = parse_args()
    identified_file = os.path.abspath(os.path.expanduser(args.identified_file))
    train_file = os.path.abspath(os.path.expanduser(args.train_file))
    grid_test_file = os.path.abspath(os.path.expanduser(args.grid_test_file))
    random_test_file = os.path.abspath(os.path.expanduser(args.random_test_file))
    output_file = os.path.abspath(os.path.expanduser(args.output_file))

    identified_model = load_identified_model(identified_file)
    train_meta, train_samples = _load_dataset(train_file)
    _, grid_samples = _load_dataset(grid_test_file)
    _, random_samples = _load_dataset(random_test_file)

    base_frame = identified_model["metadata"].get("base_frame", train_meta.get("base_frame", "base_link"))
    gripper_frame = identified_model["metadata"].get("gripper_frame", train_meta.get("gripper_frame", "link6"))
    urdf_file = identified_model["metadata"]["urdf_file"]
    chain = [j for j in _build_chain(urdf_file, base_frame, gripper_frame) if _is_movable_joint(j)]
    chain_joint_names = [j.name for j in chain]

    train_entries = build_entries(train_samples, chain, identified_model, chain_joint_names)
    residual_model = fit_residual_model(
        train_entries=train_entries,
        lambda_grid=parse_float_list(args.lambda_grid),
        scale_factor_grid=parse_float_list(args.scale_factor_grid),
        folds=int(args.cv_folds),
    )

    baseline_train_rows, baseline_train_quality = _evaluate_baseline(
        train_samples, identified_model["baseline_gripper_t_target"]
    )
    baseline_grid_rows, baseline_grid_quality = _evaluate_baseline(
        grid_samples, identified_model["baseline_gripper_t_target"]
    )
    baseline_rand_rows, baseline_rand_quality = _evaluate_baseline(
        random_samples, identified_model["baseline_gripper_t_target"]
    )

    # Reuse the exact second-pass identified results already saved on disk.
    with open(identified_file, "r", encoding="utf-8") as f:
        second_eval_payload = yaml.safe_load(f)
    identified_train_quality = second_eval_payload["evaluations"]["train"]["identified"]
    identified_grid_quality = second_eval_payload["evaluations"]["grid_test"]["identified"]
    identified_rand_quality = second_eval_payload["evaluations"]["random_test"]["identified"]
    identified_train_rows = second_eval_payload["per_sample_errors"]["train"]["identified"]
    identified_grid_rows = second_eval_payload["per_sample_errors"]["grid_test"]["identified"]
    identified_rand_rows = second_eval_payload["per_sample_errors"]["random_test"]["identified"]

    residual_train_rows, residual_train_quality = evaluate_identified_with_residual(
        train_samples, chain, identified_model, residual_model, chain_joint_names
    )
    residual_grid_rows, residual_grid_quality = evaluate_identified_with_residual(
        grid_samples, chain, identified_model, residual_model, chain_joint_names
    )
    residual_rand_rows, residual_rand_quality = evaluate_identified_with_residual(
        random_samples, chain, identified_model, residual_model, chain_joint_names
    )

    payload = {
        "metadata": {
            "created_at": now_iso(),
            "mode": "tcp_full_residual_comp_fit_eval",
            "identified_file": identified_file,
            "train_file": train_file,
            "grid_test_file": grid_test_file,
            "random_test_file": random_test_file,
            "feature_definition": "predicted_target_translation_xyz + predicted_target_rotvec + chain_joint_positions",
            "base_frame": base_frame,
            "gripper_frame": gripper_frame,
            "camera_frame": train_meta.get("camera_frame"),
            "target_frame": train_meta.get("target_frame"),
            "target_tag_family": train_meta.get("target_tag_family"),
            "target_tag_id": train_meta.get("target_tag_id"),
            "tcp_vis_definition": train_meta.get("tcp_vis_definition"),
            "tcp_task_definition": train_meta.get("tcp_task_definition"),
            "chain_joint_names": chain_joint_names,
        },
        "residual_model": {
            "type": "rbf_ridge_translation_only",
            "lambda": float(residual_model["lambda"]),
            "length_scale": float(residual_model["length_scale"]),
            "feature_mean": [float(x) for x in residual_model["feature_mean"].tolist()],
            "feature_std": [float(x) for x in residual_model["feature_std"].tolist()],
            "cv": residual_model["cv"],
        },
        "evaluations": {
            "train": {
                "baseline": baseline_train_quality,
                "identified": identified_train_quality,
                "identified_plus_residual": residual_train_quality,
            },
            "grid_test": {
                "baseline": baseline_grid_quality,
                "identified": identified_grid_quality,
                "identified_plus_residual": residual_grid_quality,
            },
            "random_test": {
                "baseline": baseline_rand_quality,
                "identified": identified_rand_quality,
                "identified_plus_residual": residual_rand_quality,
            },
        },
        "per_sample_errors": {
            "train": {
                "baseline": baseline_train_rows,
                "identified": identified_train_rows,
                "identified_plus_residual": residual_train_rows,
            },
            "grid_test": {
                "baseline": baseline_grid_rows,
                "identified": identified_grid_rows,
                "identified_plus_residual": residual_grid_rows,
            },
            "random_test": {
                "baseline": baseline_rand_rows,
                "identified": identified_rand_rows,
                "identified_plus_residual": residual_rand_rows,
            },
        },
    }

    os.makedirs(os.path.dirname(output_file), exist_ok=True)
    with open(output_file, "w", encoding="utf-8") as f:
        yaml.safe_dump(payload, f, sort_keys=False)

    def fmt(q: dict) -> str:
        return (
            f"mean_t={float(q['mean_translation_error_m'])*1000.0:7.3f} mm  "
            f"p95_t={float(q['p95_translation_error_m'])*1000.0:7.3f} mm  "
            f"mean_r={float(q['mean_rotation_error_deg']):6.3f} deg"
        )

    print("")
    print("TCP-full residual compensation fit/eval summary")
    print(
        f"  residual model: lambda={payload['residual_model']['lambda']:.5f}, "
        f"length_scale={payload['residual_model']['length_scale']:.5f}, "
        f"cv_translation_residual_rmse={payload['residual_model']['cv']['cv_translation_residual_rmse_m']*1000.0:.3f} mm"
    )
    print("")
    print(f"  train identified:              {fmt(identified_train_quality)}")
    print(f"  train identified+residual:     {fmt(residual_train_quality)}")
    print(f"  grid identified:               {fmt(identified_grid_quality)}")
    print(f"  grid identified+residual:      {fmt(residual_grid_quality)}")
    print(f"  random identified:             {fmt(identified_rand_quality)}")
    print(f"  random identified+residual:    {fmt(residual_rand_quality)}")
    print("")
    print(f"Saved result to {output_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
