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
    _evaluate_identified,
    _fk,
    _is_movable_joint,
    _load_dataset,
    _quality_from_errors,
    _rotvec_to_rot,
    invert_transform,
    rotation_matrix_angle_deg,
)
from tcp_full_residual_comp_fit_eval import (  # type: ignore
    build_entries,
    build_feature_vector,
    fit_rbf_ridge,
    load_identified_model,
    median_pairwise_distance,
    predict_identified_target,
    predict_rbf,
    standardize_apply,
    standardize_fit,
)
from tcp_full_rotation_residual_fit_eval import (  # type: ignore
    build_rotation_entries,
    fit_rotation_residual_model,
)


def now_iso() -> str:
    return datetime.now().astimezone().isoformat(timespec="seconds")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "High-tier TCP-full combined pose residual fit/eval. Rebuilds the saved "
            "translation residual and rotation residual models on top of the current "
            "identified model, then evaluates identified vs identified+translation "
            "+rotation residual on train/grid/random/external sets."
        )
    )
    parser.add_argument("--identified-file", default=os.path.join(RELEASE_ROOT, "data/global_model/model_outputs/model_geometric_identification_fixedmount.yaml"))
    parser.add_argument("--translation-residual-file", default=os.path.join(RELEASE_ROOT, "data/global_model/model_outputs/model_translation_residual_rbf.yaml"))
    parser.add_argument("--rotation-residual-file", default=os.path.join(RELEASE_ROOT, "data/global_model/model_outputs/model_rotation_residual_rbf.yaml"))
    parser.add_argument("--train-file", default=os.path.join(RELEASE_ROOT, "data/global_model/datasets/dataset_global_train_pnp_unflipped.yaml"))
    parser.add_argument("--grid-test-file", default=os.path.join(RELEASE_ROOT, "data/global_model/datasets/dataset_global_grid_test_pnp_unflipped.yaml"))
    parser.add_argument("--random-test-file", default=os.path.join(RELEASE_ROOT, "data/global_model/datasets/dataset_global_random_test_pnp_unflipped.yaml"))
    parser.add_argument("--external-file", default=os.path.join(RELEASE_ROOT, "data/global_model/datasets/dataset_global_external_validation_pnp_unflipped.yaml"))
    parser.add_argument("--output-file", default=os.path.join(RELEASE_ROOT, "derived/evaluation_global_models_external_refit.yaml"))
    return parser.parse_args()


def load_translation_residual_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        payload = yaml.safe_load(f)
    return payload["residual_model"]


def load_rotation_residual_config(path: str) -> dict:
    with open(path, "r", encoding="utf-8") as f:
        payload = yaml.safe_load(f)
    return payload["rotation_residual_model"]


def fit_translation_residual_model_fixed(train_entries: list[dict], config: dict) -> dict:
    x = np.array([e["feature"] for e in train_entries], dtype=float)
    y = np.array([e["residual_translation"] for e in train_entries], dtype=float)
    mean, std = standardize_fit(x)
    xs = standardize_apply(x, mean, std)
    # Rebuild the model with the saved hyperparameters on the full train set.
    model = fit_rbf_ridge(
        xs,
        y,
        length_scale=float(config["length_scale"]),
        lam=float(config["lambda"]),
    )
    model["feature_mean"] = mean
    model["feature_std"] = std
    model["cv"] = config.get("cv", {})
    return model


def fit_rotation_residual_model_fixed(train_entries: list[dict], config: dict) -> dict:
    x = np.array([e["feature"] for e in train_entries], dtype=float)
    y = np.array([e["residual_rotvec"] for e in train_entries], dtype=float)
    mean, std = standardize_fit(x)
    xs = standardize_apply(x, mean, std)
    model = fit_rbf_ridge(
        xs,
        y,
        length_scale=float(config["length_scale"]),
        lam=float(config["lambda"]),
    )
    model["feature_mean"] = mean
    model["feature_std"] = std
    model["cv"] = config.get("cv", {})
    return model


def evaluate_identified_with_pose_residual(
    samples,
    chain,
    identified_model: dict,
    translation_model: dict,
    rotation_model: dict,
    chain_joint_names: list[str],
):
    rows = []
    for sample in samples:
        pred_identified = predict_identified_target(sample, chain, identified_model)
        feature = build_feature_vector(sample, pred_identified, chain_joint_names).reshape(1, -1)

        xs_t = standardize_apply(feature, translation_model["feature_mean"], translation_model["feature_std"])
        delta_t = predict_rbf(translation_model, xs_t).reshape(3)

        xs_r = standardize_apply(feature, rotation_model["feature_mean"], rotation_model["feature_std"])
        delta_rotvec = predict_rbf(rotation_model, xs_r).reshape(3)

        pred_comp = np.array(pred_identified, copy=True)
        pred_comp[:3, 3] = pred_comp[:3, 3] + delta_t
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
                "predicted_residual_tx_m": float(delta_t[0]),
                "predicted_residual_ty_m": float(delta_t[1]),
                "predicted_residual_tz_m": float(delta_t[2]),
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
    translation_residual_file = os.path.abspath(os.path.expanduser(args.translation_residual_file))
    rotation_residual_file = os.path.abspath(os.path.expanduser(args.rotation_residual_file))
    train_file = os.path.abspath(os.path.expanduser(args.train_file))
    grid_test_file = os.path.abspath(os.path.expanduser(args.grid_test_file))
    random_test_file = os.path.abspath(os.path.expanduser(args.random_test_file))
    external_file = os.path.abspath(os.path.expanduser(args.external_file))
    output_file = os.path.abspath(os.path.expanduser(args.output_file))

    identified_model = load_identified_model(identified_file)
    translation_cfg = load_translation_residual_config(translation_residual_file)
    rotation_cfg = load_rotation_residual_config(rotation_residual_file)

    train_meta, train_samples = _load_dataset(train_file)
    _, grid_samples = _load_dataset(grid_test_file)
    _, random_samples = _load_dataset(random_test_file)
    external_meta, external_samples = _load_dataset(external_file)

    base_frame = identified_model["metadata"].get("base_frame", train_meta.get("base_frame", "base_link"))
    gripper_frame = identified_model["metadata"].get("gripper_frame", train_meta.get("gripper_frame", "link6"))
    urdf_file = identified_model["metadata"]["urdf_file"]
    chain = [j for j in _build_chain(urdf_file, base_frame, gripper_frame) if _is_movable_joint(j)]
    chain_joint_names = [j.name for j in chain]

    # Rebuild both residual models using the saved best hyperparameters on the same train set.
    trans_train_entries = build_entries(train_samples, chain, identified_model, chain_joint_names)
    rot_train_entries = build_rotation_entries(train_samples, chain, identified_model, chain_joint_names)
    translation_model = fit_translation_residual_model_fixed(trans_train_entries, translation_cfg)
    rotation_model = fit_rotation_residual_model_fixed(rot_train_entries, rotation_cfg)

    baseline_train_rows, baseline_train_quality = _evaluate_baseline(train_samples, identified_model["baseline_gripper_t_target"])
    baseline_grid_rows, baseline_grid_quality = _evaluate_baseline(grid_samples, identified_model["baseline_gripper_t_target"])
    baseline_rand_rows, baseline_rand_quality = _evaluate_baseline(random_samples, identified_model["baseline_gripper_t_target"])
    baseline_ext_rows, baseline_ext_quality = _evaluate_baseline(external_samples, identified_model["baseline_gripper_t_target"])

    with open(identified_file, "r", encoding="utf-8") as f:
        identified_payload = yaml.safe_load(f)
    identified_train_quality = identified_payload["evaluations"]["train"]["identified"]
    identified_grid_quality = identified_payload["evaluations"]["grid_test"]["identified"]
    identified_rand_quality = identified_payload["evaluations"]["random_test"]["identified"]
    identified_train_rows = identified_payload["per_sample_errors"]["train"]["identified"]
    identified_grid_rows = identified_payload["per_sample_errors"]["grid_test"]["identified"]
    identified_rand_rows = identified_payload["per_sample_errors"]["random_test"]["identified"]

    identified_ext_rows, identified_ext_quality = _evaluate_identified(
        external_samples,
        chain,
        identified_model["gripper_t_target"],
        identified_model["joint_offsets_rad"],
        identified_model["origin_xyz_corr_m"],
        identified_model["origin_rpy_corr_rad"],
    )

    pose_train_rows, pose_train_quality = evaluate_identified_with_pose_residual(
        train_samples, chain, identified_model, translation_model, rotation_model, chain_joint_names
    )
    pose_grid_rows, pose_grid_quality = evaluate_identified_with_pose_residual(
        grid_samples, chain, identified_model, translation_model, rotation_model, chain_joint_names
    )
    pose_rand_rows, pose_rand_quality = evaluate_identified_with_pose_residual(
        random_samples, chain, identified_model, translation_model, rotation_model, chain_joint_names
    )
    pose_ext_rows, pose_ext_quality = evaluate_identified_with_pose_residual(
        external_samples, chain, identified_model, translation_model, rotation_model, chain_joint_names
    )

    payload = {
        "metadata": {
            "created_at": now_iso(),
            "mode": "tcp_full_pose_residual_fit_eval",
            "identified_file": identified_file,
            "translation_residual_file": translation_residual_file,
            "rotation_residual_file": rotation_residual_file,
            "train_file": train_file,
            "grid_test_file": grid_test_file,
            "random_test_file": random_test_file,
            "external_file": external_file,
            "feature_definition": "predicted_target_translation_xyz + predicted_target_rotvec + chain_joint_positions",
            "target_definition": "translation residual + rotation residual on top of identified prediction",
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
        "translation_residual_model": {
            "type": "rbf_ridge_translation_only",
            "lambda": float(translation_model["lambda"]),
            "length_scale": float(translation_model["length_scale"]),
            "feature_mean": [float(x) for x in translation_model["feature_mean"].tolist()],
            "feature_std": [float(x) for x in translation_model["feature_std"].tolist()],
            "cv": translation_model.get("cv", {}),
        },
        "rotation_residual_model": {
            "type": "rbf_ridge_rotation_only",
            "lambda": float(rotation_model["lambda"]),
            "length_scale": float(rotation_model["length_scale"]),
            "feature_mean": [float(x) for x in rotation_model["feature_mean"].tolist()],
            "feature_std": [float(x) for x in rotation_model["feature_std"].tolist()],
            "cv": rotation_model.get("cv", {}),
        },
        "evaluations": {
            "train": {
                "baseline": baseline_train_quality,
                "identified": identified_train_quality,
                "identified_plus_pose_residual": pose_train_quality,
            },
            "grid_test": {
                "baseline": baseline_grid_quality,
                "identified": identified_grid_quality,
                "identified_plus_pose_residual": pose_grid_quality,
            },
            "random_test": {
                "baseline": baseline_rand_quality,
                "identified": identified_rand_quality,
                "identified_plus_pose_residual": pose_rand_quality,
            },
            "external": {
                "baseline": baseline_ext_quality,
                "identified": identified_ext_quality,
                "identified_plus_pose_residual": pose_ext_quality,
            },
        },
        "per_sample_errors": {
            "train": {
                "baseline": baseline_train_rows,
                "identified": identified_train_rows,
                "identified_plus_pose_residual": pose_train_rows,
            },
            "grid_test": {
                "baseline": baseline_grid_rows,
                "identified": identified_grid_rows,
                "identified_plus_pose_residual": pose_grid_rows,
            },
            "random_test": {
                "baseline": baseline_rand_rows,
                "identified": identified_rand_rows,
                "identified_plus_pose_residual": pose_rand_rows,
            },
            "external": {
                "baseline": baseline_ext_rows,
                "identified": identified_ext_rows,
                "identified_plus_pose_residual": pose_ext_rows,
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
            f"mean_t={float(q['mean_translation_error_m']) * 1000.0:7.3f} mm  "
            f"p95_t={float(q['p95_translation_error_m']) * 1000.0:7.3f} mm  "
            f"mean_r={float(q['mean_rotation_error_deg']):6.3f} deg"
        )

    print("")
    print("TCP-full combined pose residual fit/eval summary")
    print(
        f"  translation residual model: lambda={payload['translation_residual_model']['lambda']:.5f}, "
        f"length_scale={payload['translation_residual_model']['length_scale']:.5f}, "
        f"cv_translation_residual_rmse={payload['translation_residual_model']['cv'].get('cv_translation_residual_rmse_m', float('nan'))*1000.0:.3f} mm"
    )
    print(
        f"  rotation residual model:    lambda={payload['rotation_residual_model']['lambda']:.5f}, "
        f"length_scale={payload['rotation_residual_model']['length_scale']:.5f}, "
        f"cv_rotation_residual_rmse={payload['rotation_residual_model']['cv'].get('cv_rotation_residual_rmse_rad', float('nan'))*180.0/math.pi:.3f} deg"
    )
    print("")
    print(f"  train identified:                {fmt(identified_train_quality)}")
    print(f"  train identified+pose_residual:  {fmt(pose_train_quality)}")
    print(f"  grid identified:                 {fmt(identified_grid_quality)}")
    print(f"  grid identified+pose_residual:   {fmt(pose_grid_quality)}")
    print(f"  random identified:               {fmt(identified_rand_quality)}")
    print(f"  random identified+pose_residual: {fmt(pose_rand_quality)}")
    print(f"  external identified:             {fmt(identified_ext_quality)}")
    print(f"  external identified+pose_residual:{fmt(pose_ext_quality)}")
    print("")
    print(f"Saved result to {output_file}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
