# Verification — 30 November 2026

The study was verified locally on CPU using the existing workspace Python
environment. These checks exercise software and FE consistency, not the final
surrogate's production accuracy. Full study training has not been run on Sunbird.

## Physics and geometry

Five isolated FE/geometry tests passed:

- Smooth Colebrook residual and the specified Gnielinski expression.
- Rounded-rectangle area/perimeter against analytical values.
- Same-family enforcement, hole separation and permutation-independent identity.
- FE heat balance and heat-flux linearity for both families with one and two holes.
- Nested Halton prefixes and turbulent Reynolds numbers.

The default OOD planner produced 50 unique valid two-circle cases and 50
unique valid two-rounded-rectangle cases. Checking both mass-flow endpoints
on every sampled hole gave Re approximately 27187–506903.

A further 10-case FE dataset was generated at the production 128x96 grid and
96-segment boundary resolution. It includes ID training/holdouts and both
two-hole OOD families. Four representative mesh comparisons halved maxh from
0.8 mm to 0.4 mm. Cartesian temperature RMSE differences were below 0.00060 K;
relative FE heat-balance residuals were below 6e-14. These are representative
checks; use the supplied mesh-check command on the actual full generated data.
The full-grid rounded-rectangle and two-hole previews were visually inspected.

## Model and complete workflow

Six isolated ML/data tests passed:

- All four activation grids have 25 cells and support operating-input conditioning.
- Chunked/full-grid updates agree, including gradients on the operating inputs.
- Size-study scales and holdouts are frozen, and OOD data remains outside training.
- Resumed CPU training reproduces uninterrupted weights and histories exactly.
- Mismatched operating metadata and OOD-as-training datasets are rejected.
- Validation temperatures do not influence training normalization.

The complete miniature study passed: smoke generation, four one-cell activation
grids, three LR trials and selection, six final size/seed models, separate ID/OOD
evaluation, activation figures, scaling and seed summaries, baseline-123
comparisons, cached field reports, operating-input figures, benchmark and mesh
refinement. CPU field-report rendering was checked separately after evaluation.
Its one/two-epoch predictions are verification artifacts, not research results.

## Launchers and repository isolation

Bash syntax checks passed independently for cpu.sh, gpu.sh and the complete
Sunbird command guide. The Windows Bash runtime required execution outside the
sandbox for these syntax-only checks. The actual launchers were not submitted
to Sunbird from this workspace, and local CUDA execution was not tested.

The recorded source-study file hashes are unchanged. Both existing study
repositories remained clean. No commits, pushes or Git remote changes were made.
Generated data, checkpoints, figures and logs are under ignored verification
directories; the production study.json remains at the agreed default settings.
