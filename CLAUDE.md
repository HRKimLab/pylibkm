# CLAUDE.md

This file provides guidance to Claude Code when working with code in this repository.

## Overview

**pylibkm** is a Python port of parts of NeuRLab's MATLAB toolbox `libkm`
(source of truth: `Z:\km_lab\libkm`). Currently only `libtimeseries`'s
`plot_timecourseMD.m` pipeline is ported (data_type `'stream'`/`'stream_2D'`
only -- `'timestamp'` is not implemented in the MATLAB MD version either, so
it isn't here). If you need MATLAB behavior for something not listed below,
read the corresponding `.m` file in `Z:\km_lab\libkm` rather than guessing --
this port is partial and some of it intentionally deviates from the MATLAB
source (see "Known deviations" below).

## Setup

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e .[test]
```

Dependencies: numpy, scipy, matplotlib, scikit-learn (PCA), pytest.

## Pipeline / module map

`libtimeseries/`:
- `align.py` -- `train2array_varwinmd`: align `[Time, Neuron]` stream to events -> `[TimeWin, Neuron, Trial]`
- `rate.py` -- `compute_rate_md`: wraps `train2array_varwinmd`, converts x to seconds, optional baseline subtraction
- `grouping.py` -- `grp2coloridx`: assigns 1-based group ids + colormap from a grouping variable
- `avggrp.py` -- `compute_avggrp_tnc`: per-group mean/sem/std/numel + time resampling -> `PsthMD`
- `statespace.py` -- `tcn2ss`/`ss2tcn` (careful: `order='F'` reshapes, to match MATLAB column-major semantics) and `analyze_state_space` (z-score, pairwise/Euclidean/Mahalanobis distance, RSA, PCA)
- `plotting.py` -- `plot_raster_image` + `plot_psma_md` (nNeuron==1), `plot_mxmygrp_tr` + `plot_two_neuron_trajectory` (nNeuron==2), `plot3_tcn` (nNeuron>2, PCA trajectory)
- `timecourse.py` -- `plot_timecourse_md`: the orchestrator; dispatches plotting by neuron count

Call `plot_timecourse_md(data_type, ts_resp, trigger, trial_start, trial_end, grp, ...)` as the main entry point; it returns a `TimecourseMDResult(psth, state_space, axes)`.

## Data conventions (read before writing new code against this)

- **Time units**: `trigger`/`trial_start`/`trial_end` are milliseconds from session start (or `trial_start`/`trial_end` may be a scalar ms offset relative to `trigger`) -- same convention as the MATLAB source. `psth.x` and everything downstream of `compute_rate_md` is in **seconds**.
- **Axis order is NOT consistent across functions** -- this mirrors the MATLAB source's own inconsistency, not a Python-side bug:
  - `rate_rsp` / `array_rsp` / `psth.rate_rsp`: `[Time, Neuron, Trial]`
  - `psth.mean` / `psth.sem` / `psth.std` / `psth.numel` (from `compute_avggrp_tnc`): `[Time, Neuron, Group]`
  - `analyze_state_space`'s `rsp_tcn` input: `[Time, Cond, Neuron]` -- note Neuron and Group/Cond are swapped relative to `psth.mean`. `plot_timecourse_md` does `psth.mean.transpose(0, 2, 1)` before calling it; do the same if you call `analyze_state_space` directly on a `PsthMD`.
- **Group id (`grpid`)** is 1-based (matching MATLAB), stored as `float` with `NaN` marking invalid/excluded trials. Valid group ids run `1..n_color`. When indexing a 0-based numpy array by group, use `grpid == i_g` for `i_g` in `range(1, n_color + 1)`, or `psth.cmap[i_g - 1]` / `psth.gname[i_g - 1]` for the corresponding color/label.
- **`PsthMD.array_rsp`** is set by `plot_timecourse_md` *after* `compute_avggrp_tnc` returns (matching MATLAB) -- it is NOT time-resampled the way `psth.mean`/`psth.rate_rsp` are.

## Scope: what's intentionally not ported

- `data_type='timestamp'` -- not implemented in `compute_rateMD.m` for the MD version; not implemented here either.
- Statistical testing (`test_diff`, `pDiff`/`pBaseDiff`, ROC) from `compute_avggrpTNC.m` -- skipped per explicit scoping decision. `PsthMD.pDiff`/`pBaseDiff`/`roc` are always `None`.
- `plot3_TCN.m`'s animation/UI callbacks (travel button, video export) -- GUI-only, not portable; only the static trajectory plot is ported.

## Known deviations from the MATLAB source (intentional)

The MATLAB `libss`/MD files are explicitly "under development" and contain a
couple of apparent bugs. Where found, this port implements the evidently
*intended* behavior instead of reproducing the bug, and documents it inline:
- `compute_avggrpTNC.m`'s `idx_sorted_by_num` computation collapses to a
  near no-op due to an operator-order slip. `avggrp.py` instead sorts groups
  by total valid-sample count (matching the non-MD `compute_avggrp.m`'s
  documented intent).
- `plot_timecourseMD.m`'s `nNeuron==2` branch indexes
  `array_rsp(:,idx_trials,1)`, which is out-of-bounds given `array_rsp`'s
  actual `[Time, Neuron, Trial]` shape. `plot_two_neuron_trajectory` instead
  uses `array_rsp[:, i_neuron, idx_trials]`.

If you find another MATLAB oddity while extending this port, apply the same
standard: implement the intended behavior, leave a comment explaining the
MATLAB discrepancy, don't silently "fix" it without a comment.

## Testing / MATLAB parity

`tests/test_vs_matlab.py` cross-checks the compute pipeline (alignment, rate,
group averaging, `TCN2ss`/`ss2TCN`, `analyze_state_space` including PCA)
against real MATLAB output, using fixtures in `tests/fixtures/*.mat`
generated from `Z:\km_lab\libkm` via the MATLAB MCP tools on synthetic data
(seeded `rng(0)` in MATLAB). Plotting functions (`plot_mxmygrp_tr`,
`plot3_tcn`, `plot_psma_md`, `plot_raster_image`) have no independent numeric
output to check against MATLAB and are validated visually instead (not
covered by the pytest suite).

To regenerate fixtures after changing the MATLAB-facing math, re-run the
MATLAB snippets that produced `tests/fixtures/*.mat` (see this session's
history, or reconstruct via `mcp__matlab__evaluate_matlab_code` against
`Z:\km_lab\libkm` -- add `Z:\km_lab\libkm` to path, generate synthetic input,
call the corresponding `.m` function, save relevant variables with `save()`).

Two precision gotchas hit while building these tests, worth knowing before
debugging a near-miss numeric mismatch against MATLAB:
- MATLAB's `zscore.m` normalizes std by `N-1` (`np.std(..., ddof=1)`), not `N`.
- MATLAB's `fitgmdist` (used for the Mahalanobis-distance baseline fit)
  produces the `N`-normalized (biased) MLE covariance (`np.cov(..., ddof=0)`),
  not `cov()`'s default `N-1`.

Run tests with `.venv\Scripts\python.exe -m pytest`.
