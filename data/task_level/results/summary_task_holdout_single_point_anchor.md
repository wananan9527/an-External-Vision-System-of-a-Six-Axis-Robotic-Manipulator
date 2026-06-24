# Laser Holdout Anchor Validation Summary 01

## Setup
- Base local plane result: `evaluation_task_holdout_fit12_pre_anchor.yaml`
- Anchor-corrected plane result: `evaluation_task_holdout_fit13_single_point_anchor.yaml`
- Independent holdout replay dataset: `dataset_task_holdout_independent_3pt_replayx3.yaml`

## Anchor
- Anchor point: `holdout_01 = (20, 0)`
- Applied in-plane shift: `dx=-8.428 mm`, `dy=+7.829 mm`

## Overall anchored replay result
- mean planar error: `1.334 mm`
- median planar error: `1.512 mm`
- max planar error: `1.922 mm`
- success @ 2 mm: `9/9`

## Non-anchor independent result
- mean planar error: `1.698 mm`
- median planar error: `1.676 mm`
- max planar error: `1.922 mm`
- success @ 2 mm: `6/6`

## Per-point means
- `holdout_01`: mean `0.607 mm`, max `0.908 mm`
- `holdout_02`: mean `1.891 mm`, max `1.922 mm`
- `holdout_03`: mean `1.505 mm`, max `1.520 mm`

## Interpretation
A single task-origin anchor point is enough to remove the dominant constant offset on the moved task plane. After anchoring, the remaining non-anchor holdout points stay around 1.5-1.9 mm, which is consistent with a strong local task-plane model.
