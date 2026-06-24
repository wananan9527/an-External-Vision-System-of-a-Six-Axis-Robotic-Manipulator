# Local-Only Affine Task-Plane Baseline

- Feature source: `target_xyz`
- Train file: `data/task_level/datasets/dataset_task_local_calibration_5pt_symmetric.yaml`
- Train samples used: `15`
- Include taught captures: `False`

| Evaluation split | Samples | Mean planar error / mm | Max planar error / mm |
| --- | ---: | ---: | ---: |
| Current task-plane validation set | 12 | 4.810 | 5.371 |
| Independent task-point holdout set | 9 | 10.617 | 12.559 |
