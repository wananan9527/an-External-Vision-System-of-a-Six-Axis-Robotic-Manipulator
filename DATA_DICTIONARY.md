# Data Dictionary

This file summarizes the main variables used in the released datasets and
result files. Units are encoded in the field names whenever possible.

## Scope

The archive contains offline analysis data for the manuscript. Task-level
errors are dry-run replay deviations with respect to taught task-plane
reference coordinates. They are not externally measured laser-material
processing errors.

## Common Runtime Fields

| Field | Meaning | Unit or allowed values |
|---|---|---|
| `pose_label` | Label of the captured robot/target pose. | text |
| `point_label` | Label of the task-plane point. | text |
| `repeat_index` | Repeated capture index for a task point. | integer |
| `captured_at` | Capture timestamp recorded by the acquisition script. | ISO-like local time |
| `home_error_code`, `move_error_code` | Robot motion status codes. A value of `0` indicates successful motion in the released successful samples. | integer |
| `decision_margin` | AprilTag detector decision margin for the accepted tag detection. | detector score |
| `decision_margin_family` | AprilTag family accepted by the runtime gate. | `tag36h11` |
| `decision_margin_id` | AprilTag ID accepted by the runtime gate. | `0` |
| `camera_target_tf_age_sec_mean`, `camera_target_tf_age_sec_max` | Age of the camera-to-target TF information during acquisition. | seconds |
| `tf_stamp_delta_sec_mean`, `tf_stamp_delta_sec_max` | Timestamp-consistency diagnostic for TF messages. | seconds |

## Pose and Stability Fields

| Field | Meaning | Unit |
|---|---|---|
| `camera_target_tx_m`, `camera_target_ty_m`, `camera_target_tz_m` | Camera-to-target translation components. | metres |
| `camera_target_qx`, `camera_target_qy`, `camera_target_qz`, `camera_target_qw` | Camera-to-target quaternion in xyzw order. | unit quaternion |
| `camera_target_roll_deg`, `camera_target_pitch_deg`, `camera_target_yaw_deg` | Euler-angle summary of the accepted camera-to-target pose. | degrees |
| `camera_target_translation_std_norm_m` | Norm of repeated camera-to-target translational standard deviation. | metres |
| `camera_target_rotation_mean_abs_err_deg` | Repeated-pose rotational mean absolute deviation. | degrees |
| `base_gripper_*` | Runtime base-to-gripper pose fields. | metres, quaternion, or degrees |
| `base_target_runtime_*` | Runtime base-to-target pose fields after TF composition. | metres, quaternion, or degrees |
| `base_camera_runtime_*` | Runtime base-to-camera pose fields after TF composition. | metres, quaternion, or degrees |

## Joint Fields

| Field | Meaning | Unit |
|---|---|---|
| `joint1_rad` to `joint6_rad` | Measured joint angles at capture. | radians |
| `joint1_deg` to `joint6_deg` | Measured joint angles at capture. | degrees |
| `target_joint*_rad`, `target_joint*_deg` | Commanded or target joint configuration for the capture. | radians or degrees |
| `delta_joint*_deg`, `delta_from_home_joint*_deg` | Joint offset from the reference or home configuration. | degrees |

## Global-Model Result Fields

| Field | Meaning | Unit |
|---|---|---|
| `translation_error_m` | Euclidean translation error for a global pose estimate. | metres |
| `rotation_error_deg` | Rotation error for a global pose estimate. | degrees |
| `baseline` | Nominal uncalibrated model result. | model label |
| `identified` | Geometric-identification model result. | model label |
| `identified_plus_pose_residual` | Geometric-identification model after residual compensation. | model label |

## Task-Level Result Fields

| Field | Meaning | Unit |
|---|---|---|
| `target_plane_x_mm`, `target_plane_y_mm` | Taught task-plane reference coordinate. | millimetres |
| `measured_plane_x_mm`, `measured_plane_y_mm`, `measured_plane_z_mm` | Predicted or replayed task-plane coordinate. | millimetres |
| `plane_dx_mm`, `plane_dy_mm`, `plane_dz_mm` | Coordinate residual relative to the task-plane reference. | millimetres |
| `planar_error_mm` | Two-dimensional planar error on the task plane. | millimetres |
| `normal_offset_mm` | Offset along the task-plane normal. | millimetres |
| `task_error_3d_mm` | Three-dimensional task-coordinate error. | millimetres |
| `laser_travel_mm` | Travel distance reported by the task replay calculation. | millimetres |
| `runtime_replay` | Dry-run replay result using runtime observed target poses. | result label |

## Independent Holdout Anchor Fields

The file `summary_task_holdout_single_point_anchor.md` records the additional
independent-point replay check. In that analysis, `holdout_01 = (20, 0)` was
used as the single in-plane anchor point. The reported non-anchor independent
summary excludes this anchor point and uses only `holdout_02` and `holdout_03`.

## Missing Values and Path Normalization

Empty cells indicate unavailable metadata for that capture or result. Historical
private paths were replaced with normalized placeholders such as
`data/original_eval_data_path_removed` or `package_root_path_removed`; released
files should be accessed through the paths documented in `MANIFEST.csv` and
`REPRODUCIBILITY.md`.
