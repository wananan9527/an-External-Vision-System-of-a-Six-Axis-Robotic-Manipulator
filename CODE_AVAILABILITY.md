# Code Availability

This repository contains the custom Python scripts used to generate, inspect, and reproduce the processed results released with the manuscript.

The `code/` directory includes:

- global geometric-identification and residual-compensation scripts;
- task-plane local fitting and dry-run replay evaluation scripts;
- local-only affine baseline script;
- quick released-result inspection script;
- plotting scripts for the released main figures;
- small helper modules required by the released scripts.

The released code is intended to inspect the deposited evidence chain and reproduce the processed analyses from the released datasets where the necessary inputs are present. The canonical manuscript-verification route is the released result files together with `code/inspect_released_results.py`, the plotting scripts, checksums, and the baseline script documented in `REPRODUCIBILITY.md`. This archive is not a complete hardware deployment package for the original ROS 2 robot system. Hardware-specific camera drivers, robot-control launch files, and real-time safety procedures depend on the local experimental setup and are outside the reproducibility scope of this archive.

See `REPRODUCIBILITY.md` for example commands and the expected level of reproducibility.
