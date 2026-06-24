# Reproducibility Guide

## Scope

This archive supports inspection and reproduction of the evidence chain reported in the manuscript:

- global-model train/test/external-validation datasets;
- final geometric-identification and residual-compensation outputs;
- task-level local-calibration, validation, holdout, and baseline outputs;
- source data and exported files for the main figures;
- minimal Python scripts used for analysis and plotting.

The archive does not provide a turn-key ROS 2 hardware deployment environment. The original robot-control and camera-acquisition stack depends on local hardware, ROS 2 configuration, and safety procedures. The released code focuses on offline analysis and result reproduction from the released datasets.

## Environment

Recommended environment:

- Python 3.10 or newer
- `numpy`
- `scipy`
- `opencv-python`
- `PyYAML`
- `Pillow`

Install the Python dependencies with:

```bash
python3 -m pip install -r requirements.txt
```

## Integrity Check

After downloading the archive, verify file integrity from the repository root:

```bash
sha256sum -c checksums.sha256
```

## Quick Result Inspection

To print the main released numerical results without re-fitting the models, run:

```bash
python3 code/inspect_released_results.py
```

This script reads the released YAML result files and reports the global-model
external validation errors, task-plane validation errors, independent holdout
results, and local affine baseline.

## Main Released Results

The processed result files used by the manuscript are already included:

- `data/global_model/model_outputs/evaluation_global_models_external_pose42.yaml`
- `data/task_level/results/evaluation_task_validation_fit12_final_strategy.yaml`
- `data/task_level/results/evaluation_task_holdout_fit12_pre_anchor.yaml`
- `data/task_level/results/evaluation_task_holdout_fit13_single_point_anchor.yaml`
- `data/task_level/results/baseline_local_affine_task_mapping.yaml`

For transparency, the archive also includes the pre-anchor and single-point-anchor holdout results. The reported 1.698 mm / 1.922 mm independent holdout result refers to the remaining non-anchor points after the practical single-point in-plane anchor adjustment.

## Regenerating Figure Source Data and Figures

From the repository root:

```bash
python3 code/plot_global_model_comparison.py \
  --eval-file data/global_model/model_outputs/evaluation_global_models_external_pose42.yaml \
  --output-json figures/fig7/source_global_model_comparison_external_pose42.json \
  --output-svg figures/fig7/figure_global_model_comparison_external_pose42.svg \
  --output-png figures/fig7/figure_global_model_comparison_external_pose42.png
```

```bash
python3 code/plot_task_plane_strategy_comparison.py
```

The convergence figure source data are released as `figures/fig5/source_geometric_identification_convergence.json`.

## Regenerating the Local-Only Affine Baseline

From the repository root:

```bash
python3 code/run_local_affine_baseline.py \
  --train-file data/task_level/datasets/dataset_task_local_calibration_5pt_symmetric.yaml \
  --validation-file data/task_level/datasets/dataset_task_validation_current_plane_4pt_replayx3.yaml \
  --holdout-file data/task_level/datasets/dataset_task_holdout_independent_3pt_replayx3.yaml \
  --output-file derived/baseline_local_affine_task_mapping_refit.yaml \
  --markdown-file derived/baseline_local_affine_task_mapping_refit.md
```

Create the `derived/` directory first if needed. Files in `derived/` are regenerated outputs and are not required for checking the released evidence chain.

## Notes on Re-Fitting Global and Task Models

The scripts `tcp_full_identify_fit_eval.py`, `tcp_full_residual_comp_fit_eval.py`, `tcp_full_rotation_residual_fit_eval.py`, `tcp_full_pose_residual_fit_eval.py`, `fit_task_plane_local_model.py`, and `evaluate_task_plane_results.py` are provided for transparency. They expose the modelling pipeline and can be run against the released datasets and model-output files where the necessary inputs are present.

Some full re-fitting paths rely on experiment-specific metadata from the original robot workspace and should not be treated as the canonical manuscript-verification route. For manuscript verification, the primary reproducible artefacts are the released datasets, processed model outputs, figure source data, checksums, the quick result-inspection script, and the plotting/baseline scripts listed above.

## Citation

If this archive is used, cite the DOI record generated for the released repository and the associated manuscript.
