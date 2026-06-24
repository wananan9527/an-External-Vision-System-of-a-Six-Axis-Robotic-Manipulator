#!/usr/bin/env python3

import argparse
import math
import os
import sys
from datetime import datetime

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
    _rot_to_rotvec,
    _rotvec_to_rot,
)
from handeye_tools.transform_utils import (  # type: ignore
    invert_transform,
    rotation_matrix_angle_deg,
    transform_dict_to_matrix,
)
from tcp_full_residual_comp_fit_eval import (  # type: ignore
    build_feature_vector,
    fit_rbf_ridge,
    load_identified_model,
    median_pairwise_distance,
    parse_float_list,
    predict_identified_target,
    predict_rbf,
    standardize_apply,
    standardize_fit,
)


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "High-tier TCP-full rotation residual compensation fit/eval on top of "
            "second-pass identification. Trains a rotation-only residual regressor "
            "and evaluates identified vs identified+rotation_residual."
        )
    )
    parser.add_argument("--identified-file", default=os.path.join(RELEASE_ROOT, "data/global_model/model_outputs/model_geometric_identification_fixedmount.yaml"))
    parser.add_argument("--train-file", default=os.path.join(RELEASE_ROOT, "data/global_model/datasets/dataset_global_train_pnp_unflipped.yaml"))
    parser.add_argument("--grid-test-file", default=os.path.join(RELEASE_ROOT, "data/global_model/datasets/dataset_global_grid_test_pnp_unflipped.yaml"))
    parser.add_argument("--random-test-file", default=os.path.join(RELEASE_ROOT, "data/global_model/datasets/dataset_global_random_test_pnp_unflipped.yaml"))
    parser.add_argument("--external-file", default=os.path.join(RELEASE_ROOT, "data/global_model/datasets/dataset_global_external_validation_pnp_unflipped.yaml"))
    parser.add_argument("--output-file", default=os.path.join(RELEASE_ROOT, "derived/model_rotation_residual_refit.yaml"))
    parser.add_argument("--cv-folds", type=int, default=5)
    parser.add_argument("--lambda-grid", default="1e-4,1e-3,1e-2,1e-1")
    parser.add_argument("--scale-factor-grid", default="0.5,1.0,1.5,2.0")
    return parser.parse_args()


def build_rotation_entries(samples, chain, model: dict, chain_joint_names: list[str]) -> list[dict]:
    entries = []
    for sample in samples:
        pred_target = predict_identified_target(sample, chain, model)
        err = invert_transform(pred_target) @ sample.base_t_target_runtime
        residual_rotvec = _rot_to_rotvec(err[:3, :3])
        entries.append(
            {
                "sample": sample,
                "pred_target": pred_target,
                "feature": build_feature_vector(sample, pred_target, chain_joint_names),
                "residual_rotvec": residual_rotvec,
            }
        )
    return entries


def cv_select_hparams(entries: list[dict], lambda_grid: list[float], scale_factor_grid: list[float], folds: int) -> dict:
    x = np.array([e["feature"] for e in entries], dtype=float)
    y = np.array([e["residual_rotvec"] for e in entries], dtype=float)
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
                train_idx = np.array([i for i in range(n) if i not in set(val_idx.tolist())], dtype=int)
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
                "cv_rotation_residual_rmse_rad": mean_score,
            }
            if best is None or mean_score < best["cv_rotation_residual_rmse_rad"]:
                best = candidate
    assert best is not None
    return best


def fit_rotation_residual_model(train_entries: list[dict], lambda_grid: list[float], scale_factor_grid: list[float], folds: int) -> dict:
    best = cv_select_hparams(train_entries, lambda_grid, scale_factor_grid, folds)
    x = np.array([e["feature"] for e in train_entries], dtype=float)
    y = np.array([e["residual_rotvec"] for e in train_entries], dtype=float)
    mean, std = standardize_fit(x)
    xs = standardize_apply(x, mean, std)
    base_ls = median_pairwise_distance(xs)
    length_scale = max(1e-6, base_ls * float(best["scale_factor"]))
    model = fit_rbf_ridge(xs, y, length_scale=length_scale, lam=float(best["lambda"]))
    model["feature_mean"] = mean
    model["feature_std"] = std
    model["cv"] = best
    return model


def evaluate_identified_with_rotation_residual(samples, chain, identified_model: dict, residual_model: dict, chain_joint_names: list[str]):
    rows = []
    for sample in samples:
        pred_identified = predict_identified_target(sample, chain, identified_model)
        feature = build_feature_vector(sample, pred_identified, chain_joint_names).reshape(1, -1)
        xs = standardize_apply(feature, residual_model["feature_mean"], residual_model["feature_std"])
        delta_rotvec = predict_rbf(residual_model, xs).reshape(3)
        pred_comp = np.array(pred_identified, copy=True)
        pred_comp[:3, :3] = pred_comp[:3, :3] @ _rotvec_to_rot(delta_rotvec)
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
                "predicted_residual_rx_rad": float(delta_rotvec[0]),
                "predicted_residual_ry_rad": float(delta_rotvec[1]),
                "predicted_residual_rz_rad": float(delta_rotvec[2]),
                "predicted_residual_angle_deg": float(np.linalg.norm(delta_rotvec) * 180.0 / math.pi),
            }
        )
    return rows, _quality_from_errors(rows)


def main() -> int:
    args = parse_args()
    identified_file = os.path.abspath(os.path.expanduser(args.identified_file))
    train_file = os.path.abspath(os.path.expanduser(args.train_file))
    grid_test_file = os.path.abspath(os.path.expanduser(args.grid_test_file))
    random_test_file = os.path.abspath(os.path.expanduser(args.random_test_file))
    external_file = os.path.abspath(os.path.expanduser(args.external_file))
    output_file = os.path.abspath(os.path.expanduser(args.output_file))

    identified_model = load_identified_model(identified_file)
    train_meta, train_samples = _load_dataset(train_file)
    _, grid_samples = _load_dataset(grid_test_file)
    _, random_samples = _load_dataset(random_test_file)
    external_meta, external_samples = _load_dataset(external_file)

    base_frame = identified_model["metadata"].get("base_frame", train_meta.get("base_frame", "base_link"))
    gripper_frame = identified_model["metadata"].get("gripper_frame", train_meta.get("gripper_frame", "link6"))
    urdf_file = identified_model["metadata"]["urdf_file"]
    chain = [j for j in _build_chain(urdf_file, base_frame, gripper_frame) if _is_movable_joint(j)]
    chain_joint_names = [j.name for j in chain]

    train_entries = build_rotation_entries(train_samples, chain, identified_model, chain_joint_names)
    residual_model = fit_rotation_residual_model(
        train_entries=train_entries,
        lambda_grid=parse_float_list(args.lambda_grid),
        scale_factor_grid=parse_float_list(args.scale_factor_grid),
        folds=int(args.cv_folds),
    )

    baseline_train_rows, baseline_train_quality = _evaluate_baseline(train_samples, identified_model["baseline_gripper_t_target"])
    baseline_grid_rows, baseline_grid_quality = _evaluate_baseline(grid_samples, identified_model["baseline_gripper_t_target"])
    baseline_rand_rows, baseline_rand_quality = _evaluate_baseline(random_samples, identified_model["baseline_gripper_t_target"])
    baseline_ext_rows, baseline_ext_quality = _evaluate_baseline(external_samples, identified_model["baseline_gripper_t_target"])

    with open(identified_file, "r", encoding="utf-8") as f:
        second_eval_payload = yaml.safe_load(f)
    identified_train_quality = second_eval_payload["evaluations"]["train"]["identified"]
    identified_grid_quality = second_eval_payload["evaluations"]["grid_test"]["identified"]
    identified_rand_quality = second_eval_payload["evaluations"]["random_test"]["identified"]
    identified_train_rows = second_eval_payload["per_sample_errors"]["train"]["identified"]
    identified_grid_rows = second_eval_payload["per_sample_errors"]["grid_test"]["identified"]
    identified_rand_rows = second_eval_payload["per_sample_errors"]["random_test"]["identified"]

    from tcp_full_identify_fit_eval import _evaluate_identified  # type: ignore
    identified_ext_rows, identified_ext_quality = _evaluate_identified(
        external_samples,
        chain,
        identified_model["gripper_t_target"],
        identified_model["joint_offsets_rad"],
        identified_model["origin_xyz_corr_m"],
        identified_model["origin_rpy_corr_rad"],
    )

    rot_train_rows, rot_train_quality = evaluate_identified_with_rotation_residual(
        train_samples, chain, identified_model, residual_model, chain_joint_names
    )
    rot_grid_rows, rot_grid_quality = evaluate_identified_with_rotation_residual(
        grid_samples, chain, identified_model, residual_model, chain_joint_names
    )
    rot_rand_rows, rot_rand_quality = evaluate_identified_with_rotation_residual(
        random_samples, chain, identified_model, residual_model, chain_joint_names
    )
    rot_ext_rows, rot_ext_quality = evaluate_identified_with_rotation_residual(
        external_samples, chain, identified_model, residual_model, chain_joint_names
    )

    payload = {
        "metadata": {
            "created_at": now_iso(),
            "mode": "tcp_full_rotation_residual_fit_eval",
            "identified_file": identified_file,
            "train_file": train_file,
            "grid_test_file": grid_test_file,
            "random_test_file": random_test_file,
            "external_file": external_file,
            "feature_definition": "predicted_target_translation_xyz + predicted_target_rotvec + chain_joint_positions",
            "target_definition": "rotation residual only in rotvec space",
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
        "rotation_residual_model": {
            "type": "rbf_ridge_rotation_only",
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
                "identified_plus_rotation_residual": rot_train_quality,
            },
            "grid_test": {
                "baseline": baseline_grid_quality,
                "identified": identified_grid_quality,
                "identified_plus_rotation_residual": rot_grid_quality,
            },
            "random_test": {
                "baseline": baseline_rand_quality,
                "identified": identified_rand_quality,
                "identified_plus_rotation_residual": rot_rand_quality,
            },
            "external": {
                "baseline": baseline_ext_quality,
                "identified": identified_ext_quality,
                "identified_plus_rotation_residual": rot_ext_quality,
            },
        },
        "per_sample_errors": {
            "train": {
                "baseline": baseline_train_rows,
                "identified": identified_train_rows,
                "identified_plus_rotation_residual": rot_train_rows,
            },
            "grid_test": {
                "baseline": baseline_grid_rows,
                "identified": identified_grid_rows,
                "identified_plus_rotation_residual": rot_grid_rows,
            },
            "random_test": {
                "baseline": baseline_rand_rows,
                "identified": identified_rand_rows,
                "identified_plus_rotation_residual": rot_rand_rows,
            },
            "external": {
                "baseline": baseline_ext_rows,
                "identified": identified_ext_rows,
                "identified_plus_rotation_residual": rot_ext_rows,
            },
        },
        "dataset_summary": {
            "external_sample_count": int(len(external_samples)),
            "external_source_metadata": external_meta,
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
    print("TCP-full rotation residual fit/eval summary")
    print(
        f"  rotation residual model: lambda={payload['rotation_residual_model']['lambda']:.5f}, "
        f"length_scale={payload['rotation_residual_model']['length_scale']:.5f}, "
        f"cv_rotation_residual_rmse={payload['rotation_residual_model']['cv']['cv_rotation_residual_rmse_rad']*180.0/math.pi:.3f} deg"
    )
    print("")
    print(f"  train identified:                     {fmt(identified_train_quality)}")
    print(f"  train identified+rotation_residual:   {fmt(rot_train_quality)}")
    print(f"  grid identified:                      {fmt(identified_grid_quality)}")
    print(f"  grid identified+rotation_residual:    {fmt(rot_grid_quality)}")
    print(f"  random identified:                    {fmt(identified_rand_quality)}")
    print(f"  random identified+rotation_residual:  {fmt(rot_rand_quality)}")
    print(f"  external identified:                  {fmt(identified_ext_quality)}")
    print(f"  external identified+rotation_residual:{fmt(rot_ext_quality)}")
    print("")
    print(f"Saved result to {output_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
