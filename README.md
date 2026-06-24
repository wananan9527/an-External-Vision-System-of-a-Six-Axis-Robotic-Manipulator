# Public Data Release for the Manuscript

This package contains the processed datasets, source data, and minimal scripts used to support the manuscript:

**Global Visual Modeling and Task-Level Precision Transfer for an External Vision System of a Six-Axis Robotic Manipulator**

## Package structure

- `data/camera/`: camera intrinsics and calibration report.
- `data/global_model/datasets/`: train/test/external-validation datasets for the global-model experiments.
- `data/global_model/model_outputs/`: final geometric-identification / residual-compensation outputs and the main external-validation evaluation file.
- `data/global_model/metadata/`: released robot/model metadata needed by the analysis scripts.
- `data/task_level/datasets/`: local calibration, current task-plane validation, and independent holdout replay datasets.
- `data/task_level/model_outputs/`: released task-plane local model output for the final adopted strategy.
- `data/task_level/results/`: task-level evaluation outputs, including the sparse/intermediate/final local strategies, the pre-anchor holdout evaluation, the single-point anchored holdout evaluation, and the local affine baseline.
- `data/task_level/metadata/`: explicit task-plane point definitions used in the paper.
- `figures/`: source data and exported figure files.
- `code/`: analysis, plotting, baseline, and helper scripts used to inspect or regenerate the released results.
- `DATA_DICTIONARY.md`: short definitions of the main released variables and units.

## Reproducibility files

- `REPRODUCIBILITY.md`: user guide and example commands.
- `CODE_AVAILABILITY.md`: code-release scope and limitations.
- `requirements.txt`: Python package requirements for the released analysis scripts.
- `checksums.sha256`: file integrity checksums.

For a quick numerical check of the main released results, run:

```bash
python3 code/inspect_released_results.py
```

## Important note on the independent holdout result

The released package intentionally keeps the **single-point anchor** analysis because it is part of the evidence chain behind the reported independent holdout accuracy.

- `data/task_level/results/evaluation_task_holdout_fit12_pre_anchor.yaml` contains the independent holdout evaluation **before** anchor correction.
- `data/task_level/results/evaluation_task_holdout_fit13_single_point_anchor.yaml` contains the independent holdout evaluation **after** a single-point in-plane anchor correction using `holdout_01 = (20, 0)`.
- `data/task_level/results/summary_task_holdout_single_point_anchor.md` summarizes both the overall anchored replay result and the **non-anchor** holdout result.

In particular, the non-anchor independent result reported after anchoring is:

- mean planar error: **1.698 mm**
- max planar error: **1.922 mm**

## File naming policy

All files in this public package use normalized English names that group them by role:

- `dataset_...` for released dataset files
- `model_...` or `evaluation_...` for processed outputs
- `baseline_...` for baseline results
- `source_...` / `figure_...` for figure data and exports

## Path normalization

Original private absolute paths used during local experimentation were removed or normalized in the copied text files. Historical metadata fields are preserved when useful, but they should be interpreted as release-package references rather than executable local workstation paths.

## Reproducibility scope

This is a **paper data and code release**, not a full ROS hardware-deployment workspace. It is intended to expose the datasets, processed results, figure source data, and analysis scripts needed to inspect the published evidence chain.

Hardware-specific ROS 2 launch files, robot-control procedures, and real-time safety logic depend on the local experimental setup and are not required for reproducing the released offline analyses.
