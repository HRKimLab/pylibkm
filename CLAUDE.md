# CLAUDE.md

This file provides guidance to Claude Code when working with code in this repository.

## Overview

**pylibkm** is a Python port of parts of NeuRLab's MATLAB toolbox `libkm`
(source of truth: `Z:\km_lab\libkm`). Currently ported: `libtimeseries`'s
`plot_timecourseMD.m` pipeline (data_type `'stream'`/`'stream_2D'` only --
`'timestamp'` is not implemented in the MATLAB MD version either, so it
isn't here), `plot_timecourse.m`'s non-MD sibling pipeline (`'timestamp'`,
`'stream'`, and numeric-covariate data types), a slice of
`libpopulation`'s multi-session/population plotting (`plot_mpsths`,
`plot_mpsth_xneuron`, and their hard dependencies -- see `libtimeseries/population.py`
below; see `demo/` for a worked example of all three), a slice of
`libbigtable`'s per-session result aggregation (`LoadPopulationData5Key.m`
and `SaveResults.m` -- see `libbigtable/` below), and a slice of
`libpopulation`'s nonparametric-stats-integrated plotting (bar/scatter/
histogram group comparisons, xy/line tuning-curve plots -- see
`libpopulation/` below). `libkm`'s other subsystems (the rest of
`libpopulation`, the rest of `libbigtable`, `libff`, `libss` beyond what
the MD pipeline needs, most of `libutil`) are not yet ported -- porting
"everything in libkm" is an explicitly staged,
multi-round effort; check recent git history / conversation context for
what's next before assuming a given `.m` file has no Python equivalent. If
you need MATLAB behavior for something not listed below, read the
corresponding `.m` file in `Z:\km_lab\libkm` rather than guessing -- this
port is partial and some of it intentionally deviates from the MATLAB
source (see "Known deviations" below).

## Setup

```
python -m venv .venv
.venv\Scripts\python.exe -m pip install -e .[test]
```

Dependencies: numpy, scipy, matplotlib, scikit-learn (PCA), pytest.

## Pipeline / module map

`libtimeseries/`:
- `align.py` -- `train2array_varwinmd`: align `[Time, Neuron]` stream to events -> `[TimeWin, Neuron, Trial]`.
  Also the non-MD, single-channel siblings: `train2array_varwin` (thin wrapper around
  `train2array_varwinmd`), `train2array_fixwin` (fixed-window alignment), `ts2array`
  (timestamp -> trial-based binary array) -- see `compute_rate.m`'s port below.
- `rate.py` -- `compute_rate_md`: wraps `train2array_varwinmd`, converts x to seconds, optional baseline subtraction.
  Also the non-MD `compute_rate` (all `data_type` branches: numeric covariate-binning,
  `'timestamp'`, `'stream'`/`'stream_2D'`, `'stream_lineplot'`) and `compute_psth`
  (histogram-based PSTH via `ts2array`).
- `grouping.py` -- `grp2coloridx`: assigns 1-based group ids + colormap from a grouping variable
- `colors.py` -- `get_cmap` (group colors) and `get_parula_cmap` (MATLAB's default
  `imagesc`/`image()` colormap since R2014b -- not a matplotlib built-in, so the exact
  256-color LUT was pulled directly from MATLAB via `parula(256)` and cached in
  `parula_colormap.csv`; regenerate the same way if it's ever lost). Used by
  `plot_timecourse.py:image_continuous_array` so raster colors match MATLAB exactly.
- `avggrp.py` -- `compute_avggrp_tnc`: per-group mean/sem/std/numel + time resampling -> `PsthMD`.
  Also the non-MD `compute_avggrp` -> `Psth` (2D, single-channel; statistical-testing
  fields intentionally not ported -- see "Scope" below). `Psth.event` (not `PsthMD`)
  holds per-group median event timing (seconds), keyed by event name -- populated by
  `plot_timecourse()` when `event`/`event_header` are given (matches MATLAB's
  `psth.event = m_sEvents`, a `table` there; a plain `dict[str, np.ndarray]` here) and
  read back by `population.py`'s `get_mpsths_events`/`plot_mpsths` across many psths.
- `plot_timecourse.py` -- non-MD raster+PSTH plotting layer: `plot_timecourse` (the
  orchestrator, wraps `compute_rate`+`compute_avggrp`), `image_continuous_array`
  ('stream'/numeric-covariate raster), `plot_raster_array` ('timestamp' dot raster),
  `plot_psma` (mean+/-SEM PSTH), `mark_group_on_plot`, `get_plot_range`, event-overlay
  helpers (`compute_events_on_psth`/`plot_events_on_psth`/`plot_events_on_raster`),
  `shade_plot`. Parallels `plotting.py`'s MD equivalents. See `demo/` for a worked
  example and MATLAB-vs-Python visual comparison.
- `psth_io.py` -- PSTH persistence: `save_psth` (port of `asave_psth.m`),
  `load_psth` (Python equivalent of MATLAB's plain `load(fpath)`),
  `load_psth_fpaths` (port of `load_psth_fpaths.m`: load+combine a list of
  files), and the `psth_to_dict`/`dict_to_psth`/`dict_to_psth_md` conversion
  helpers between `Psth`/`PsthMD` and the MATLAB-`.mat`-compatible dict
  representation. Files round-trip with real MATLAB in both directions
  (verified manually against `Z:\km_lab\libkm`'s actual `asave_psth.m`) --
  see "Scope" and the persistence-specific notes below for the `.mat`
  format and reliability decisions behind this module.
- `population.py` -- multi-session/population plotting (`libpopulation`'s
  `plot_mpsths.m`/`plot_mpsth_xneuron.m` and their hard dependencies):
  `str2unitkey5` (unit-name -> `[mid,sid,rid,tid,uid]` parsing),
  `sort_psth_structs`, `adjust_psth_range`, `homogenize_psths` (x-range
  intersection + most-common-`n_grp` selection across a `dict[str, Psth]`
  "cPSTH"), `get_mpsths_events` (aggregates `Psth.event` across many psths
  via nanmedian/nanstd), `set_mpsth_titles`, `plot_continuous_array` (thin
  wrapper reusing `plot_timecourse.py:image_continuous_array`), `plot_mpsths`
  (`plot_type` `'line'`/`'image'`, `individual_psths`, `base_lim`,
  `event_header`), `plot_mpsth_xneuron` (`plot_type='psth'` only -- see
  "Scope" below). MATLAB's `cPSTH` (struct-of-named-psths) is a plain
  `dict[str, Psth]` here, same representation `psth_io.py`'s loaders
  already return. See "Scope" below for what's deliberately not ported out
  of this category, and `tests/test_population.py`/`demo/` for validation.
- `statespace.py` -- `tcn2ss`/`ss2tcn` (careful: `order='F'` reshapes, to match MATLAB column-major semantics) and `analyze_state_space` (z-score, pairwise/Euclidean/Mahalanobis distance, RSA, PCA)
- `plotting.py` -- `plot_raster_image` + `plot_psma_md` (nNeuron==1), `plot_mxmygrp_tr` + `plot_two_neuron_trajectory` (nNeuron==2), `plot3_tcn` (nNeuron>2, PCA trajectory)
- `timecourse.py` -- `plot_timecourse_md`: the orchestrator; dispatches plotting by neuron count

Call `plot_timecourse_md(data_type, ts_resp, trigger, trial_start, trial_end, grp, ...)` as the main entry point; it returns a `TimecourseMDResult(psth, state_space, axes)`.

`libbigtable/`: a separate top-level package (mirrors the MATLAB folder
layout), not part of `libtimeseries` -- see "Scope" below for the full
in/out list and design rationale.
- `population_data.py` -- `load_population_data` (port of
  `LoadPopulationData5Key.m`, redesigned as a function -- see "Known
  deviations" below), `read_cell_data_key` (port of `ReadCellDataKey.m`,
  an internal helper), `save_results` (port of `SaveResults.m`).
  `load_population_data` builds one big `PopulationData.apd` array
  (`[entity, feature]`, first 5 columns always unitkey5) across many
  per-session `.dat` result files, using `libtimeseries.population.str2unitkey5`
  for key parsing -- `libbigtable` depends on `libtimeseries` for this one
  helper, same as MATLAB's own `libbigtable` depends on `libpopulation`'s
  `str2unitkey5.m`.

`libpopulation/`: another separate top-level package (mirrors the MATLAB
folder layout) -- nonparametric-stats-integrated plotting. See "Scope"
below for the full in/out list and the "Known deviations" section for the
`signrank`/`ranksum` exact-vs-approximate threshold finding and other
design decisions.
- `grouping.py` -- `cols2grp` (port of `libutil/cols2grp.m`: matrix-to-
  grouped-column reshaper), plus internal `grp2idx`/`grpstats` helpers
  replacing MATLAB Statistics Toolbox functions of the same name (numeric
  groups only; `grpstats` supports `'mean'`/`'sem'`/`'std'`/`'numel'`/
  `'median'`/`'gname'`/a callable).
- `stats.py` -- `test_same_dist` (nonparametric path only -- see "Scope"),
  `signrank`/`ranksum` (MATLAB-threshold-matched wrappers around
  `scipy.stats.wilcoxon`/`mannwhitneyu`), `friedman_test` (manual
  chi-square-approximation implementation, since
  `scipy.stats.friedmanchisquare` refuses fewer than 3 conditions but
  `plot_barpair.m` calls MATLAB's `friedman` with 2), `corr_n` (port of
  `corrN.m`), `orthogonal_regress` (closed-form equivalent of the external
  `regress_perp.m` -- see "Known deviations"), `gen_reg_line_data` (port
  of `GenRegLineData.m`).
- `plotting.py` -- bar/scatter/histogram plotting: `plot_bargrp`,
  `plot_barpair`, `plot_barpair_grp` (both `test_mode` values --
  `'allpairs'` and `'withingrp'`, the latter needed by
  `demo_timecourse_data_analysis.py`'s previously-deferred case 13c),
  `plot_scatter`, `plotsqscatter`, `plot_histgrp`, `plot_histsig`,
  `disp_multiple_comparison_results`.
- `xy_plots.py` -- xy/line (tuning-curve) plots: `draw_errorbar` (port of
  `libtimeseries/draw_errorbar.m` in MATLAB -- `'bar'`/`'line'`/`'none'`/
  `'patch'` modes; `'patch'` mirrors the shaded-region pattern
  `plot_timecourse.py:plot_psma` already uses for SEM shading),
  `plot_xygrp`, `plot_xmygrp`, `plot_xyerr`, `plot_xmyerr`.
- See `tests/test_population_plots.py`/`demo/demo_population_functions.py`/
  `demo/demo_bigtable.py`'s `main_plotting_cells` for validation.

## Data conventions (read before writing new code against this)

- **Time units**: `trigger`/`trial_start`/`trial_end` are milliseconds from session start (or `trial_start`/`trial_end` may be a scalar ms offset relative to `trigger`) -- same convention as the MATLAB source. `psth.x` and everything downstream of `compute_rate_md` is in **seconds**.
- **Axis order is NOT consistent across functions** -- this mirrors the MATLAB source's own inconsistency, not a Python-side bug:
  - `rate_rsp` / `array_rsp` / `psth.rate_rsp`: `[Time, Neuron, Trial]`
  - `psth.mean` / `psth.sem` / `psth.std` / `psth.numel` (from `compute_avggrp_tnc`): `[Time, Neuron, Group]`
  - `analyze_state_space`'s `rsp_tcn` input: `[Time, Cond, Neuron]` -- note Neuron and Group/Cond are swapped relative to `psth.mean`. `plot_timecourse_md` does `psth.mean.transpose(0, 2, 1)` before calling it; do the same if you call `analyze_state_space` directly on a `PsthMD`.
  - This is all MD-pipeline convention. The non-MD sibling pipeline (`compute_rate`/`compute_avggrp`/`Psth`,
    `train2array_varwin`, `train2array_fixwin`, `ts2array`) uses a **different, single-channel** convention
    instead: `rate_rsp`/`array_rsp` are `[Trial, Time]` (no neuron axis -- these functions handle one channel
    at a time) and `Psth.mean`/`sem`/`std`/`numel` are `[Group, Time]`. Don't conflate the two conventions.
- **Group id (`grpid`)** is 1-based (matching MATLAB), stored as `float` with `NaN` marking invalid/excluded trials. Valid group ids run `1..n_color`. When indexing a 0-based numpy array by group, use `grpid == i_g` for `i_g` in `range(1, n_color + 1)`, or `psth.cmap[i_g - 1]` / `psth.gname[i_g - 1]` for the corresponding color/label.
- **`PsthMD.array_rsp`** is set by `plot_timecourse_md` *after* `compute_avggrp_tnc` returns (matching MATLAB) -- it is NOT time-resampled the way `psth.mean`/`psth.rate_rsp` are.

## Scope: what's intentionally not ported

- `data_type='timestamp'` -- not implemented in `compute_rateMD.m` for the MD version; not implemented here either.
- Statistical testing (`test_diff`, `pDiff`/`pBaseDiff`, ROC) from `compute_avggrpTNC.m` -- skipped per explicit scoping decision. `PsthMD.pDiff`/`pBaseDiff`/`roc` are always `None`.
- `plot3_TCN.m`'s animation/UI callbacks (travel button, video export) -- GUI-only, not portable; only the static trajectory plot is ported.
- Statistical testing in `compute_avggrp.m` (the non-MD sibling of `compute_avggrpTNC.m`) --
  `test_diff`/`pDiff`/`pBaseDiff` (`signrank`, `ranksum`, `kruskalwallis`, `ttest`/`ttest2`, `anova1`,
  the paired `friedman`/`anova_rm` branch), 3-way ANOVA (`test_timediff`/`anovan`), `auROC`, and
  Benjamini-Hochberg FDR correction (`fdr_bh`) -- skipped per the same explicit scoping decision as
  `compute_avggrpTNC.m`. `libtimeseries/avggrp.py`'s `Psth.pDiff`/`pBaseDiff`/`roc`/`p2` are always `None`.
- `plot_timecourse.m`'s raster+PSTH plotting **is now ported** (`plot_timecourse.py`,
  covering `data_type` in `{'timestamp', 'stream', numeric-covariate}`), but with the
  following intentionally not carried over:
  - Statistical significance overlay in `plot_psma.m` (sig-mark squares for
    `pDiff`/`pBaseDiff`, p-value text from `p2`) -- consistent with `compute_avggrp`
    never computing those fields. `test_diff=1` calls still run and plot identically,
    just without the markers.
  - `grp` as a MATLAB `table`/`ginfo` object -- only plain vectors, boolean vectors,
    and 2D arrays (secondary sort columns) are supported. A table-grouped call is
    functionally identical to the equivalent vector-grouped call (the table only adds
    a label), so nothing is lost by using a vector instead.
  - `stream_2D`/`stream_lineplot` plotting branches, `psth_type='hist'`, the `lick`
    raster overlay option, `roc==2` split overlay, `use_this_psth` reuse, FDR.
  - `mark_group_on_plot.m`'s linked-overlay-axes machinery is simplified to drawing
    directly on the raster axis (matplotlib doesn't need MATLAB's separate-axes
    workaround for this).
  - See `demo/demo_timecourse_data_analysis.py` and its MATLAB-vs-Python visual
    comparison for what's been verified to match.
- **Part 2 of `demo_timecourse_data_analysis.m`** (multi-session population
  plotting) is **now ported** (`population.py`: `plot_mpsths`,
  `plot_mpsth_xneuron` + hard dependencies), with the following intentionally
  not carried over:
  - The ~10 other `plot_mpsths`-family siblings not exercised by the demo --
    `plot_mpsths_foreach`, `plot_mpsths_old`, `plot_mpsths_table`,
    `plot_mpsth_xgrp`, `plot_mpsth_xneuron_trials`, `plot_mpsth_xsubject`,
    `plot_multiple_psths`, `plot_neuron_psths`, `plot_mtimecourses`,
    `plot_combined_psth_raws`, `plot_session_timecourse` -- deferred to a
    future round once needed.
  - `plot_mpsth_xneuron`'s `plot_type='both'` -- needs `plot_timecourse`'s
    `use_this_psth` reuse path, already out of scope from the
    `plot_timecourse.py` round.
  - `homogenize_psths`'s `use_subgrp_psths=1` branch and `adjust_psth_range`'s
    `adjust_x_anyway` path -- both need `nullify_psth.m`/`modify_psth.m`,
    not ported (pure in-memory struct manipulation, no file I/O, deferred
    like the rest of the persistence category below).
  - `print_psths_loading_info.m` -- purely a console `disp()` convenience
    that prints a reloadable MATLAB command string; no functional effect.
  - Byte-exact replication of MATLAB's `ginfo` hash-encoding scheme (ASCII-sum
    hashing to pack "hash * 10000 + n_grp" into one sortable number) --
    `homogenize_psths` groups by `(n_grp, unq_grp_label tuple)` via
    `collections.Counter` instead, same *behavior*, different mechanism.
  - **`Psth.event` on a real MATLAB file**: `ginfo` loads fine via
    `scipy.io.loadmat` (a plain struct), but `event` (added to `Psth` by this
    port to carry per-group median event timing across sessions) is a genuine
    MCOS `table` object on the MATLAB side -- confirmed empirically
    (`GCaMP_TrialOn.mat`'s `event` field comes back as a `MatlabOpaque`, not
    real data). `dict_to_psth` downgrades this to `None` + a warning rather
    than crashing (same defensive pattern as `ginfo` parse failures, see
    below); `demo/`'s population cells work around it via a one-time
    MATLAB-side sidecar export, same pattern as `sample_session.mat`'s
    `event` field.
  - **`grpid` fallback**: `compute_avggrp.m` only started saving `psth.grpid`
    on 2019-11-03 (per its own comment); real files saved before that
    (confirmed against `GCaMP_TrialOn.mat`) have `grp` but not `grpid`.
    `dict_to_psth`/`dict_to_psth_md` derive it via `grp2coloridx` when
    missing, the same way `compute_avggrp.m` itself does, rather than
    requiring every legacy file to be re-saved.
  - Parts 3-4 of the demo (table-driven batch loading via
    `load_tabular_dataset_info`, large-scale neuron PSTHs) -- a separate
    subsystem, still deferred. The `asave_psth`/reload/`plot_barpair`/
    `plot_barpair_grp` tail of Part 1 **is now ported** too (cases
    06b/13b-13d in `demo_timecourse_data_analysis.py`, once
    `libpopulation`'s `plot_barpair`/`plot_barpair_grp` existed to port it
    against) -- `split_axes.m` itself (a purely cosmetic `libutil`
    subplot-position-splitter whose own return value isn't even used by
    the MATLAB cell that calls it) is simplified away rather than ported,
    same precedent as `mark_group_on_plot.m`'s linked-overlay-axes
    simplification above.
- **PSTH persistence (`psth_io.py`)** ports `asave_psth.m` and
  `load_psth_fpaths.m` only, out of `libtimeseries/`'s ~30-file "PSTH struct
  management" category:
  - `save_psth.m` -- not ported; its own docstring says "old way to save
    psth. use asave_psth instead."
  - `load_psth_files.m`/`load_all_psths.m` -- not ported; they resolve
    paths via `Y:\NeuRLab\Analysis\<mid>\`, an `EXP_ROOT` map from
    `VirMEn_Path_Def`, and `str2unitkey5`/`add_repo` -- lab-network
    infrastructure, not portable library logic. `load_psth_fpaths` (the
    "most primitive" loader per its own comment, and the one that IS
    ported) is the general primitive both of them call underneath;
    build your own path list however you like and pass it directly.
  - The rest of the category -- `combine_psths`, `filter_psth`*,
    `nullify_psth`, `modify_psth`, `refine_psth`,
    `realign_psth`, `resample_psths`, `remove_empty`, `cat_tpsths`,
    `concatenate_tpsth`, `serialize_psths`, `serialize_single_psth`,
    `select_representative_psths`,
    `sample_trials_psth`, `grp_psth_structs`, `cell2psths`, `tb2tpsths`,
    `tb2unitkey`, `psthstruct`, `psthstruct2rate`, `append_psth`,
    `combine_matfile` -- pure in-memory struct-manipulation functions
    (`homogenize_psths`/`sort_psth_structs` themselves *are* now ported,
    in `population.py` -- see above)
    (no file I/O), deferred to a future round once needed.
  - `Psth`/`PsthMD`'s `cmap`/`n_color` fields are Python-only conveniences
    not present in MATLAB's actual struct -- excluded from what
    `psth_to_dict` saves (so files match what MATLAB itself would
    produce byte-for-byte in content), recomputed from `gname` by
    `dict_to_psth`/`dict_to_psth_md` on load. `ginfo` is never populated
    by this port (table-based `grp` is out of scope, see above) so
    there's nothing for `psth_to_dict` to save either; on load, a
    foreign MATLAB file's `ginfo` is passed through best-effort and
    downgraded to `None` + a warning on any parse failure rather than
    aborting the whole load, since it's metadata, not load-bearing for
    `Psth`/`PsthMD`'s numeric core.

- **`libbigtable`'s per-session result aggregation** (`LoadPopulationData5Key.m` ->
  `load_population_data`, `ReadCellDataKey.m` -> `read_cell_data_key`,
  `SaveResults.m` -> `save_results`, all in `libbigtable/population_data.py`)
  is **now partially ported**, validated against real data
  (`Z:\km_lab\libkm\demo\<mid>\{exp_params,beh}.dat`, 10 mice, the exact
  config `demo_population_analysis_framework.m` itself uses -- see
  `tests/test_bigtable.py`). Scoped to what that real data and demo
  exercise; a lot of the ~36-file `libbigtable` category is legacy or dead
  code (confirmed via grepping all of `Z:\km_lab` for real callers):
  - `LoadPopulationData.m`/`LoadPopulationDataKey.m`/their `_old` variants/
    `LoadPopulationData_dataset.m` -- superseded by the 5Key version
    (legacy 2-4-part keys, no active non-legacy callers found anywhere).
  - `ExtractUnitInfo.m`'s TT/FP/BlackRock electrode-naming quirk handling --
    primate-era; real current `.dat` files already match `str2unitkey5`'s
    format directly, so `load_population_data` reuses that instead of
    porting this parsing logic a second time.
  - `ReadCellDataByHeaders.m` -- only called by the legacy loaders above.
  - `LoadTuningCurves.m`/`LoadTuningCurvesKey.m`/`LoadTuningCurves5Key.m` --
    a separate tuning-curve-loading pipeline. `5Key` is actively used
    elsewhere in the lab (DARamping scripts) but is commented out in the
    one runnable demo available here and would need its own real-data
    validation -- deferred to a future round.
  - `StoreResults.m` -- write-side sibling to `save_results`; more complex
    (a `global gSave` 3-mode switch: ONE_FILE/KEY_FILES/PER_HOST), no
    confirmed real (non-doc) callers found within `libkm` itself --
    deferred in favor of `SaveResults.m`, which has confirmed real callers
    (`demo_timecourse_data_analysis.m`, `demo_save_SU_results.m`) and a
    simpler API.
  - `WriteData.m` -- has real callers elsewhere in the lab (8 total) but
    none touch the aPD/demo pipeline validated this round -- deferred.
  - `AppendColsToFile.m`, `addcol2datfile.m`, `add_pcd_col.m`, `save_table.m`,
    `TC2array.m`, `LoadPopulationData_dataset.m` -- confirmed dead code (no
    external callers found anywhere in `Z:\km_lab`).
  - `transfer_beh_to_neurons.m` -- a post-`LoadPopulationData5Key` script
    that copies session-level columns (e.g. `ep2_`/`beh_`, keyed by
    `eid=-1,uid=-1`) onto every neuron-level row sharing the same
    `(mid,sid,rid)` (`fr_`-style rows, `eid`/`uid` populated). Initially
    misjudged as dead code (a grep for `transfer_beh_to_neurons(` misses
    its actual bare-script call site, `transfer_beh_to_neurons;` with no
    parens) -- confirmed via literally running
    `demo_population_analysis_framework.m` end-to-end through the MATLAB
    MCP tool that it *is* called there, right after `LoadPopulationData5Key`.
    Still out of scope for `load_population_data` itself (a distinct
    post-processing step, not part of the loader), but this is why
    `ref_bigtable_population.mat` had to be regenerated to capture `aPD`
    *before* that line runs -- the first attempt accidentally captured
    post-`transfer_beh_to_neurons` state and produced a real (since-fixed)
    test failure.
  - `pd2array.m`, `pd2tb.m`, `pd2cols.m`, `pd2sessiondata.m`,
    `pd2per_animal_sb_session.m` -- aPD reshaping/pivoting helpers; several
    are ambient-workspace-coupled (`evalin('base',...)`), none exercised
    by the runnable demo -- deferred.
  - `save_key.m`/`load_key.m` -- generic key-based `.mat` persistence,
    asymmetric real usage (only `save_key` has real callers), a separate
    concern from the text-file aPD framework -- deferred.
  - `ReadDataFileHeader.m`, `generate_header.m` -- small internal helpers
    only used by out-of-scope callers or unrelated modules -- deferred.
  - `load_tabular_dataset_info.m`/`get_datanames.m`/`get_datanames_col.m`/
    `trim2table.m` -- clean and modern, and already flagged above as a
    dependency of the deferred "Parts 3-4 of `demo_timecourse_data_analysis.m`"
    round; no real `.tsv` fixture exists anywhere under `Z:\km_lab` to
    validate against, so left bundled with that round rather than
    validated weakly here with synthetic-only MATLAB fixtures.
  - The "directory of per-unit files" branch of `LoadPopulationData5Key.m`
    (glob `*.ext`, one row per file, unitkey from filename) -- a real,
    legitimate branch, but no real per-unit-file directory exists as test
    data this round -- deferred until available. `load_population_data`
    supports only the two branches the real demo exercises: one
    accumulated file per subject (relative filename resolved via
    `analysis_root`, or an explicit per-subject path list) and a single
    shared accumulated file.
  - `tPD` (MATLAB `table` view of `aPD`) -- not ported; the project has no
    pandas dependency (`numpy`/`scipy`/`matplotlib`/`scikit-learn` only,
    see `pyproject.toml`), and a caller who wants a DataFrame can build
    one in one line (`pd.DataFrame(pop.apd, columns=pop.colname)`).

- **`libpopulation`'s nonparametric-stats-integrated plotting** (`plot_bargrp.m`,
  `plot_barpair.m`, `plot_barpair_grp.m`, `plot_scatter.m`, `plotsqscatter.m`,
  `plot_histgrp.m`, `plot_histsig.m`, `test_same_dist.m`,
  `disp_multiple_comparison_results.m`, `plot_xygrp.m`, `plot_xmygrp.m`,
  `plot_xyerr.m`, `plot_xmyerr.m`, `draw_errorbar.m`, `cols2grp.m`,
  `corrN.m`, `GenRegLineData.m`) is **now partially ported**
  (`libpopulation/`), validated against both dedicated demos
  (`demo_population_analysis_functions.m`'s synthetic data, seeded, and
  `demo_population_analysis_framework.m`'s real `aPD` from the
  `libbigtable` round). Unlike prior rounds' bolt-on `test_diff=1` flag,
  nonparametric stats are the *default* behavior here (title strings are
  literally `"N=%d, r=%.2f (p=%s)"`) -- explicit scoping decision (user
  confirmed): port the nonparametric core, skip the parametric path
  entirely:
  - `test_same_dist.m`'s parametric branch (`anova1`/`multcompare`/
    `vartestn`/`kstest`/`ttest`) and every function's `test_type='par'`/
    `'par_cond'` option -- MATLAB-Statistics-Toolbox internals with no
    clean scipy equivalent (`multcompare`'s multiple-comparison
    correction especially), and not the default anywhere. Raises
    `NotImplementedError` with a clear message instead of silently doing
    something different.
  - The ~50-file `libpopulation` directory is overwhelmingly dead/legacy
    code (confirmed via subtree-wide grep by two research agents):
    `plot_matrix09.m`, `plotmatrix_ext.m`, `plot_outcome_grp.m`,
    `plot_psychometric.m` (doesn't actually exist -- the file defines
    `plot_outcome_grp` again under the wrong name), `polar09.m`,
    `alternate_cols.m`, `compare_cols.m`, `merge_cols.m`,
    `check_table_values.m`, `datadiff.m`, `btwgrpfun.m` (unimplemented
    stub, no body), `withingrpfun.m`, `labelcells.m`, `opendata.m`,
    `plotm_mxmygrp.m` (empty file), `plotm_scatter.m`, `plotm_xygrp.m`,
    `plotsqscatter_hist.m`, `plotsqscatter_old.m`/`test_same_dist_old.m`
    (superseded), `PopAnalysisDefs.m` (primate-era hardcoded paths),
    `demo_save_SU_results.m` (trivial demo of `SaveResults`, already
    ported as `save_results`), `findcells.m` (`ginput`-based interactive
    tool), `formatdefaultfig.m` (mutates global figure defaults),
    `show_values.m` (`uitable` GUI), `GetResultFile.m`, `ReverseLine.m`.
  - `DistributeNeuronMap*.m`/`MatchNeuron*Key.m` -- tuning-curve-map
    merging scripts, same deferred category as `LoadTuningCurves*.m` from
    the `libbigtable` round (only appear commented out even in the one
    demo that mentions them).
  - `grp2cols.m` (distinct from `cols2grp.m`), `mgrp2idx.m` (only needed
    by out-of-scope `plot_mxmygrp*`), `num2bingrp.m` (filename/function
    mismatch -- defines `num2bin`, unused either way),
    `normalize_by_grp.m`, `is_sk_member.m`/`is_uk_member.m` -- real
    callers exist but none are dependencies of this round's in-scope
    functions -- deferred.
  - `plot_multiple_xmyerr.m` -- zero callers anywhere, dead.
  - `plot_mxmygrp.m` -- a real MATLAB dependency of `plot_timecourseMD.m`/
    `plot_timecourse.m`, but not wired into the current Python port
    (`plot_timecourse.py` has no equivalent call) and not exercised by
    either `libpopulation` demo -- flagged for a future round.
  - `gname2legend.m` -- confirmed to contain wrong/copy-pasted content
    (a duplicate of `plot_mxmygrp.m`'s code under the wrong function
    name), not a real implementation; verified directly it is **not**
    actually called by `plot_scatter.m` or anything else in scope here
    (which builds its own legend strings inline) -- no action needed.
  - `draw_errorbar.m`'s `'patch_tp'` mode (a transparent-vs-opaque
    cosmetic variant of `'patch'`) -- not exercised by either demo,
    deferred.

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
- `compute_rate.m`'s `off_win_len = win_len` (used to expand/trim the
  `ts2array` window so smoothing isn't cut off at trial edges) is only
  correct when `win_len` is numeric. When `win_len` is `'psp'`/`'gauss'`
  (string kernel names), `off_win_len` becomes the string itself, and the
  later arithmetic against `trial_start`/`trial_end` and array-index
  trimming does char-array arithmetic instead of erroring cleanly -- this
  branch cannot run to completion in real MATLAB regardless of how
  `array_rsp`/`x` are supplied (the trimming step always executes). Since
  there is no working MATLAB reference to match, `rate.py`'s `compute_rate`
  instead uses the evidently intended margin: the kernel half-width (150
  samples, shared by both the `'psp'` and `'gauss'` kernels) as
  `off_win_len` when `win_len` is a string.

If you find another MATLAB oddity while extending this port, apply the same
standard: implement the intended behavior, leave a comment explaining the
MATLAB discrepancy, don't silently "fix" it without a comment.

**`libbigtable`-specific deviations** (design decisions, not bug-fixes,
but worth knowing before touching `population_data.py`):
- `LoadPopulationData5Key.m` is a MATLAB *script*, not a function -- it
  reads config (`MonkOfInterest`/`ResultsExt`/`ResultsHeader`/
  `ResultsSummary`/`ResultsMultipleDelims`) out of the caller's workspace
  and uses `eval()` to inject one column-index variable per feature
  directly into the caller's workspace (e.g. `beh_MEAN_GROUP_1 = 5;`, then
  `aPD(:, beh_MEAN_GROUP_1)`). No Python equivalent exists for this, so
  `load_population_data` is a real function taking a list of `ResultSpec`
  objects (replacing the four parallel cell arrays) and returning a
  `PopulationData` object with a `col: dict[str, int]` lookup replacing
  the injected variables. `PopulationData.col` is **0-based** (Python
  convention) where MATLAB's injected variables were 1-based -- e.g.
  `col['MonkID'] == 0`, not `1`.
- `ReadCellDataByKey.m` (the function actually defined inside
  `ReadCellDataKey.m` -- a filename/function-name mismatch in the MATLAB
  source, harmless there since MATLAB dispatches by filename) calls
  `keyboard` when it detects an empty-value sentinel in the data --
  confirmed empirically via the MATLAB MCP tool that this really does drop
  a live session into an interactive debug prompt. `read_cell_data_key`
  only emits the `warnings.warn` MATLAB also does at that point; the
  `keyboard` pause is an interactive-debugging artifact, not something to
  replicate.

**`libpopulation`-specific deviations**:
- **`signrank`/`ranksum` exact-vs-approximate thresholds**: real MATLAB's
  `signrank`/`ranksum` silently switch from an exact p-value computation
  to a normal approximation above a sample-size threshold, and that
  threshold does **not** match `scipy.stats.wilcoxon`/`mannwhitneyu`'s own
  `method='auto'` heuristic -- confirmed empirically via the MATLAB MCP
  tool (not stated precisely in `help signrank`/`help ranksum`):
  `signrank` uses exact for N<=15, approximate for N>=16; `ranksum` uses
  exact when `min(n1,n2)<=9`, approximate otherwise. `libpopulation/stats.py`'s
  `signrank`/`ranksum` wrappers select the method explicitly to match --
  this was a real, reproducible test failure (`plot_histgrp`'s per-group
  p-values) until fixed; don't revert to bare `scipy.stats.wilcoxon(...)`/
  `mannwhitneyu(...)` calls elsewhere in this package.
- **`test_same_dist.m`'s `bNonEqualVar` is always `False`**: the source
  computes a Levene's-test p-value (`pEqualVar`) and warns on it, but
  never actually assigns it to the `bNonEqualVar` variable used to branch
  between `ranksum` and `kstest2` for 2-group comparisons -- confirmed by
  reading the source line-by-line. This makes the `kstest2` branch dead
  code in real MATLAB. `test_same_dist` replicates the *actual* (if
  accidental) always-`ranksum` behavior rather than the evidently-intended
  variance-aware branching, since real-MATLAB-output parity is what's
  being tested, not what the code "should" do.
- **`orthogonal_regress` is closed-form, not iterative**: `plot_scatter`'s
  default `regress_type='type2'` depends on `regress_perp.m`, which isn't
  in the `libkm` tree at all -- found at
  `Z:\km_lab\km_export\regress_type2\` (a separate personal-utility
  export). It minimizes perpendicular point-to-line distance via iterative
  `lsqnonlin` (confirmed by reading `regress_slope.m`/`regress_int.m`/
  `point2line.m`). This is the classic 2D total-least-squares/orthogonal-
  regression problem, which has an exact closed-form solution (covariance-
  matrix eigen-decomposition) -- `orthogonal_regress` uses that instead of
  replicating the iteration, validated numerically against real MATLAB's
  `regress_perp` output.
- **`atitle`-style stacked annotations**: MATLAB's `atitle.m` adds a text
  line *above* the existing title rather than replacing it -- functions
  like `plot_barpair` call `plot_bargrp` internally (which sets its own
  title) and then add their own `atitle` lines on top, so real MATLAB
  shows multiple stacked lines. `plotting.py`'s `_atitle` helper replicates
  this (tracks a per-axes line count via `ax._atitle_n`); don't use
  `ax.set_title(...)` a second time on an axes another in-scope function
  already titled, or the first line disappears (a real bug caught during
  visual comparison -- `plot_barpair` was overwriting
  `plot_bargrp`'s "N=..., pD=..." title).
- **The `evalin('base'/'caller', 'aPD(:,N)'/'pcd_colname{N}')`
  scalar-column-index convenience** (pass `x=5` meaning "column 5 of the
  workspace's `aPD`") and **`inputname()`-based axis auto-labeling** --
  both ambient-workspace/caller-introspection magic, not portable (no
  reliable Python equivalent to "the caller's variable name"). Python
  callers always pass arrays directly (e.g.
  `pop.apd[:, pop.col['ep2_nTrial']]` from `libbigtable.PopulationData`)
  plus an explicit optional `x_label`/`y_label` kwarg.

## PSTH persistence: `.mat` format and reliability (`psth_io.py`)

Deliberately uses `scipy.io.loadmat`/`savemat` (MATLAB's classic `.mat`
format) rather than `-v7.3`/HDF5 -- **don't switch this to `h5py`/`-v7.3`
without re-reading this section**, the tradeoff was worked through
explicitly:
- Confirmed empirically (MATLAB R2025b) that plain `save()`/
  `save(...,'-append')` -- what `asave_psth.m`/`asave.m` actually call --
  only ever produce the classic format; MATLAB only switches to HDF5 when
  `-v7.3` is explicitly requested (or a single variable exceeds 2GB).
  `scipy.io` handles the classic format fine; it cannot read `-v7.3` at all.
- `-v7.3`/HDF5 was considered and declined: it doesn't fix the class of
  problem that motivated this section (see below) -- HDF5 doesn't reclaim
  space from an overwritten-in-place dataset either, it just moves the
  same "file gets flaky after repeated overwrites" risk into a different
  container format. Writing MATLAB-readable `-v7.3` output would also mean
  hand-replicating MATLAB's specific internal HDF5 schema (`scipy.io` has
  no equivalent of `savemat` for `-v7.3`), for no benefit at psth-struct
  data sizes (KB-MB, not approaching the 2GB range where HDF5's real
  advantages -- true partial/incremental writes -- would start to matter).
- `scipy.io.savemat`'s `appendmat=True` parameter is a false friend: it
  only means "auto-append the `.mat` file *extension* to the filename if
  missing," unrelated to MATLAB's `-append` (append a *variable*,
  preserving the rest of the file). `savemat` always overwrites the whole
  target file with exactly the given dict -- there is no scipy-native
  append-a-variable capability. `save_psth` therefore does a full
  read-modify-write (load existing content if the file exists, merge in
  the new/updated variable, write the whole merged dict back) rather than
  attempting MATLAB's in-place `-append` patch. This isn't just a scipy
  limitation being worked around -- it's strictly *safer* than
  `asave.m`'s in-place patching (every write produces a clean file with
  no accumulated patch history), which is the likely root cause behind
  occasional load/write errors on existing large, repeatedly-appended
  `.mat` files.
- `scipy.io.loadmat` runs a strict compressed-length (zlib CRC) check by
  default that can reject real-world MATLAB files that MATLAB's own more
  lenient reader still opens -- especially files that have accumulated
  many in-place `-append` patches. `load_psth`/`load_psth_fpaths` catch
  that specific failure and retry once with
  `verify_compressed_data_integrity=False`, warning that the file may be
  showing early corruption symptoms, rather than either crashing outright
  or silently trusting a file that already failed one integrity check.
- **`save_psth` passes `do_compression=True` to `savemat`.** Found by
  testing against a real lab file (`Z:\UchidaLab_repos\HyungGoo\Analysis\
  270\loc_ab_RewOn.mat`, 17 psths, 1.4MB): MATLAB's default `save()`
  compresses, but `scipy.io.savemat`'s own default is
  `do_compression=False`. Re-saving that file's content through the
  read-modify-write path without the flag nearly doubled its size
  (1.42MB -> 2.5MB); with it, the re-saved size (1.41MB) matches the
  original. Without this, every append would have silently bloated the
  file over time -- reproducing, via a different mechanism, exactly the
  file-growth problem this whole design exists to avoid. Load-side needs
  no equivalent flag: `loadmat` auto-detects per-element compression.
  (Considered using scipy's private `scipy.io.matlab._mio5.MatFile5Writer
  .put_variables(..., write_header=False)` for a true low-level append
  instead of read-modify-write -- its own docstring documents this exact
  use case -- but hit a real correctness bug on the first attempt
  (`TypeError: Expecting miINT8 as data type` on read-back) and it's a
  private/underscore-prefixed module not meant for external use. Not
  worth the fragility for a cost -- one read-modify-write per save -- that
  only matters at file sizes this project doesn't have.)

## Testing / MATLAB parity

`tests/test_vs_matlab.py` cross-checks the compute pipeline (alignment, rate,
group averaging, `TCN2ss`/`ss2TCN`, `analyze_state_space` including PCA)
against real MATLAB output, using fixtures in `tests/fixtures/*.mat`
generated from `Z:\km_lab\libkm` via the MATLAB MCP tools on synthetic data
(seeded `rng(0)`/`rng(1)`/`rng(2)`/`rng(3)` in MATLAB, one seed per
fixture-generation batch -- see each fixture's own `synthetic_input*`/`ref_*`
naming for which batch it belongs to). This includes `plot_timecourse.py`'s
pure data-transform helpers -- `ts2rate`/`stream2rate`/`conv2rate`
(`ref_helper_rate.mat`), `get_plot_range` (`ref_helper_plotrange.mat`),
`compute_events_on_psth` (`ref_helper_events.mat`) -- each tested with both
single- and multi-window/multi-event/multi-group inputs, plus NaN and
out-of-bounds edge cases where the MATLAB source has special-case handling
worth pinning down. **All timing inputs in this codebase
(`trigger`/`trial_start`/`trial_end`/`onset`/`offset`) are milliseconds from
session start** (confirmed via each `.m` file's own `help` text) -- real
sessions run to 10<sup>6</sup>-scale ms values, and `stream2rate.m` in
particular uses `onset`/`offset` directly as 1-based array indices, so
`ref_helper_rate_largescale.mat` (`rng(3)`, a 200,000 ms synthetic session
with 10<sup>4</sup>-10<sup>5</sup>-scale triggers/windows) exists
specifically to catch bugs that only manifest at realistic magnitude —
don't test only with small ms values for timing-input functions. See
`tests/TEST_REPORT.md` for the exact scripts, cited example values, and
per-test breakdown. The rest of `plot_timecourse.py`
(`image_continuous_array`, `plot_raster_array`, `mark_group_on_plot`,
`plot_events_on_psth`/`_on_raster`, `shade_plot`, `plot_psma`, and
`plot_timecourse` itself) only draws to a matplotlib axis -- no numeric
return value to `assert_allclose` against MATLAB's graphics-handle-based
equivalent -- and was instead validated visually against real MATLAB output
(see `demo/`'s MATLAB-vs-Python comparison).

`tests/test_psth_io.py` (`psth_io.py`'s tests) lives in its own file rather
than `test_vs_matlab.py` since it mixes pure-Python round-trip tests with
one MATLAB-fixture-based batch (`ref_psth_saved_by_matlab.mat`, saved by
the real `asave_psth.m`) -- the module's docstring explains why the
*reverse* direction (a Python-saved file loading correctly in real MATLAB)
was verified manually via the MATLAB MCP tool instead of being automated:
there's no live MATLAB engine wired into the pytest run.

`tests/test_bigtable.py` (`libbigtable/population_data.py`'s tests) checks
`load_population_data` against real data (`Z:\km_lab\libkm\demo\<mid>\
{exp_params,beh,fr_norm}.dat`, 10 mice, `ref_bigtable_population.mat`).
Worth knowing if this fixture is ever regenerated: the first fixture
attempt hand-transcribed the `ResultSpec`s from reading
`demo_population_analysis_framework.m`'s source and only included two of
its three registered result files (missed `fr_norm.dat`/`fr_`) --
literally running the real demo end-to-end via `run(...)` through the
MATLAB MCP tool caught the gap immediately. That same full run also
caught a second, more subtle issue: capturing `aPD` too late in the
script (after `transfer_beh_to_neurons;` had already run -- see "Scope"
above) rather than immediately after `LoadPopulationData5Key;`, which
produced a real, reproducible test failure until re-captured at the right
point. Moral: for a script-shaped MATLAB source like this one (not a
single self-contained function), prefer running the actual real driver
script over hand-copying its config -- transcription and
step-boundary mistakes are easy to make and a full run catches both.
`save_results`/`read_cell_data_key` are tested via round-trip against
real MATLAB in both directions (`ref_bigtable_py_roundtrip.mat`: Python
`save_results` writes, `ReadCellDataKey.m` reads back;
`matlab_saveresults_ref.dat`: MATLAB's `SaveResults.m` writes,
`read_cell_data_key` reads back) -- same
verified-both-directions pattern as `psth_io.py`'s persistence tests.

`tests/test_population_plots.py` (`libpopulation`'s tests) checks Group A
(`plotting.py`) and Group B (`xy_plots.py`) numeric outputs (r/p/N/slope/
intercept, `grp_means`/`grp_sem`, `pDiff`/`pPair`, `mc_sig`) against two
MATLAB fixtures: `ref_population_synthetic_output.mat`
(`demo_population_analysis_functions.m`'s own call sequence, seeded
`rng(0)` for reproducibility -- the original isn't seeded; inputs saved
separately in `ref_population_synthetic_input.mat` and reused directly in
Python rather than trying to match MATLAB's RNG stream, which uses a
different algorithm and can never match numpy's) and
`ref_population_framework_output.mat` (`demo_population_analysis_framework.m`'s
plotting cells against the real `aPD` from the `libbigtable` round).
Finding the `signrank`/`ranksum` threshold mismatch (see "Known
deviations") and a `corr_n(grp, v)` argument-order bug in `plot_barpair`
both came directly out of chasing real numeric mismatches against these
fixtures -- this is what the parity-testing discipline is for. Plotting
itself (colors, legends, exact star/marker placement) is validated
visually via `demo/demo_population_functions.py` and
`demo/demo_bigtable.py`'s `main_plotting_cells`, same split as
`plot_timecourse.py`'s tests.

The same file's `ref3`-fixture tests (`ref_timecourse_barpair_output.mat`)
cover `demo_timecourse_data_analysis.py`'s previously-deferred cases
13b-13d: real (not synthetic) `quant_res` from a genuine
`plot_timecourse('stream', DAsensor, ..., 'quant_win', ...)` call against
`sample_session.mat`, `plot_barpair`/`plot_barpair_grp` (both
`test_mode`s) checked against MATLAB's own output on that exact array.
One useful lesson from building this: a demo-generated PNG can *look*
different between two runs from unrelated rendering/color choices even
when the underlying numbers are identical -- always re-verify with a
direct fixture-based numeric assertion (as here) rather than trusting a
visual impression alone when the two look different at a glance.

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

## `demo/` -- worked example + MATLAB-vs-Python visual comparison

`demo/demo_timecourse_data_analysis.py` ports the `plot_timecourse`-relevant
cells of `libtimeseries/demo_timecourse_data_analysis.m`'s Part 1
("single-session analysis") against real session data
(`Z:\km_lab\libkm\libtimeseries\sample_session.mat`; its `event` field is a
MATLAB `table` scipy can't read, so `demo/data/sample_session_event.mat`
holds a one-time flat-array export of its columns -- regenerate via MATLAB
MCP if `sample_session.mat` ever changes). Run it with
`.venv\Scripts\python.exe demo\demo_timecourse_data_analysis.py`; it writes
`demo/output/py_*.png`. There's no committed MATLAB-side script (plotting
functions have no numeric output to assert against, per the note above) --
to regenerate the `matlab_*.png` reference images, re-run the same ~14
`plot_timecourse` calls via `mcp__matlab__evaluate_matlab_code` against
`Z:\km_lab\libkm`, saving each figure with `exportgraphics`.

`main_part2()` in the same script ports Part 2 (`plot_mpsths`/
`plot_mpsth_xneuron`) against the real `GCaMP_TrialOn.mat` (8 psths,
`n_grp=3`), writing `demo/output/py_p0N_*.png`; its `event` field is loaded
from the one-time sidecar export `demo/data/gcamp_trialon_events.mat`
(regenerate via MATLAB MCP if `GCaMP_TrialOn.mat` ever changes). One MATLAB
rendering gotcha hit while generating the `matlab_p0N_*.png` references:
`exportgraphics`/`print` on a figure right after an invisible-figure batch
plot can capture a blank frame (a scene-graph timing issue, not a code bug)
-- insert `drawnow; pause(0.5-1);` before exporting if this happens. Also,
`plot_mpsth_xneuron` (via `setpanel`) always creates its own new figure and
ignores any figure handle created beforehand -- capture the real one via
`ancestor(ax(1), 'figure')` on its second return value, don't assume `gcf`
right after the call is it.

`demo/demo_bigtable.py` ports `libbigtable`'s own
`demo_population_analysis_framework.m` (`Z:\km_lab\libkm\demo\`, run
`python demo/demo_bigtable.py`): `main_load_population_data` (the
`load_population_data` load step against the real 10-mouse dataset there),
`main_plotting_cells` (that MATLAB demo's "task parameters and
behaviors"/"neural responses" `plot_bargrp`/`plot_scatter`/`plotsqscatter`/
`plot_barpair` cells, now that `libpopulation` is ported too -- numeric
parity for these exact calls is in `tests/test_population_plots.py`'s
`*_real_data_matches_matlab` tests), and `main_save_load_roundtrip` (a
`save_results`/`read_cell_data_key` round-trip). Writes
`demo/output/py_bt_*.png`.

`demo/demo_population_functions.py` ports `libpopulation/demo_population_analysis_functions.m`
(synthetic data), covering the rest of the Group A/B functions not
exercised by `demo_bigtable.py`'s real-`aPD` cells (histograms, paired
bar plots, xy/line plots). Loads the exact same seeded (`rng(0)`) input
arrays `tests/test_population_plots.py` validates against, from
`tests/fixtures/ref_population_synthetic_input.mat`, so the Python and
MATLAB reference renders are guaranteed to use identical data. Writes
`demo/output/py_pf_*.png`. To regenerate the `matlab_pf_*.png`/
`matlab_bt_p0*.png` references, re-run the same calls via
`mcp__matlab__evaluate_matlab_code` against `Z:\km_lab\libkm`, loading
`ref_population_synthetic_input.mat`/the real `aPD` (see this session's
history for the exact snippets), saving each figure with
`exportgraphics` -- `drawnow; pause(0.3);` first, same blank-frame gotcha
as the Part-2 population-plotting round above.
