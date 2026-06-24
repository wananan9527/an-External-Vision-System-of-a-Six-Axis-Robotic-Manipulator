#!/usr/bin/env python3
"""Print the main numerical results from the released data package.

This script does not re-fit any model. It reads the deposited YAML/CSV files and
prints the values needed to audit the main manuscript claims.
"""

from __future__ import annotations

from pathlib import Path
from statistics import mean, median, stdev

import yaml


RELEASE_ROOT = Path(__file__).resolve().parents[1]


def load_yaml(relative_path: str) -> dict:
    with (RELEASE_ROOT / relative_path).open("r", encoding="utf-8") as f:
        return yaml.safe_load(f)


def fmt(value: float, digits: int = 3) -> str:
    return f"{value:.{digits}f}"


def summarize_planar(rows: list[dict]) -> dict:
    errors = [float(row["planar_error_mm"]) for row in rows]
    return {
        "n": len(errors),
        "mean": mean(errors),
        "median": median(errors),
        "max": max(errors),
        "std": stdev(errors) if len(errors) > 1 else 0.0,
    }


def summarize_global_rows(rows: list[dict]) -> dict:
    pos = [float(row["translation_error_m"]) * 1000.0 for row in rows]
    rot = [float(row["rotation_error_deg"]) for row in rows]
    return {
        "n": len(rows),
        "position_mean_mm": mean(pos),
        "position_median_mm": median(pos),
        "rotation_mean_deg": mean(rot),
        "rotation_median_deg": median(rot),
    }


def print_global_results() -> None:
    data = load_yaml("data/global_model/model_outputs/evaluation_global_models_external_pose42.yaml")
    labels = {
        "baseline": "Nominal",
        "identified": "Geometric ID",
        "identified_plus_pose_residual": "Geometric ID + residual",
    }

    print("Global-model external validation")
    for key, label in labels.items():
        stats = summarize_global_rows(data["per_sample_errors"]["external"][key])
        print(
            f"  {label}: n={stats['n']}, "
            f"position mean={fmt(stats['position_mean_mm'])} mm, "
            f"orientation mean={fmt(stats['rotation_mean_deg'])} deg"
        )
    print()

    print("Residual-model generalization check")
    for split in ["train", "grid_test", "random_test", "external"]:
        geom = summarize_global_rows(data["per_sample_errors"][split]["identified"])
        res = summarize_global_rows(data["per_sample_errors"][split]["identified_plus_pose_residual"])
        print(
            f"  {split}: geometric={fmt(geom['position_mean_mm'])} mm / "
            f"{fmt(geom['rotation_mean_deg'])} deg; residual={fmt(res['position_mean_mm'])} mm / "
            f"{fmt(res['rotation_mean_deg'])} deg"
        )
    print()


def print_task_results() -> None:
    result_files = [
        (
            "Global prior only",
            "data/task_level/results/evaluation_task_validation_fit12_final_strategy.yaml",
            "identified_plus_pose_residual",
        ),
        (
            "Sparse local calibration",
            "data/task_level/results/evaluation_task_validation_fit10_sparse_local.yaml",
            "runtime_replay",
        ),
        (
            "Intermediate local calibration",
            "data/task_level/results/evaluation_task_validation_fit11_intermediate_local.yaml",
            "runtime_replay",
        ),
        (
            "Final adopted strategy",
            "data/task_level/results/evaluation_task_validation_fit12_final_strategy.yaml",
            "runtime_replay",
        ),
    ]

    print("Current task-plane validation")
    for label, path, record_key in result_files:
        data = load_yaml(path)
        stats = summarize_planar(data["per_sample_errors"][record_key])
        print(
            f"  {label}: n={stats['n']}, mean={fmt(stats['mean'])} mm, "
            f"max={fmt(stats['max'])} mm, std={fmt(stats['std'])} mm"
        )
    print()

    pre = load_yaml("data/task_level/results/evaluation_task_holdout_fit12_pre_anchor.yaml")
    pre_stats = summarize_planar(pre["per_sample_errors"]["runtime_replay"])

    anchored = load_yaml("data/task_level/results/evaluation_task_holdout_fit13_single_point_anchor.yaml")
    anchored_rows = anchored["per_sample_errors"]["runtime_replay"]
    all_anchor_stats = summarize_planar(anchored_rows)
    non_anchor_rows = [row for row in anchored_rows if row.get("point_label") != "holdout_01"]
    non_anchor_stats = summarize_planar(non_anchor_rows)

    print("Independent task-point replay")
    print(
        f"  Pre-anchor: n={pre_stats['n']}, mean={fmt(pre_stats['mean'])} mm, "
        f"max={fmt(pre_stats['max'])} mm"
    )
    print(
        f"  After single-point in-plane offset, all points: n={all_anchor_stats['n']}, "
        f"mean={fmt(all_anchor_stats['mean'])} mm, max={fmt(all_anchor_stats['max'])} mm"
    )
    print(
        f"  After single-point in-plane offset, non-anchor points only: "
        f"n={non_anchor_stats['n']}, mean={fmt(non_anchor_stats['mean'])} mm, "
        f"max={fmt(non_anchor_stats['max'])} mm"
    )
    print()

    baseline = load_yaml("data/task_level/results/baseline_local_affine_task_mapping.yaml")
    print("Local affine baseline")
    for split in ["current_validation", "independent_holdout"]:
        stats = summarize_planar(baseline["per_sample_errors"][split])
        print(f"  {split}: n={stats['n']}, mean={fmt(stats['mean'])} mm, max={fmt(stats['max'])} mm")
    print()


def main() -> int:
    print(f"Release root: {RELEASE_ROOT}")
    print()
    print_global_results()
    print_task_results()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
