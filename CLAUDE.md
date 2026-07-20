# CLAUDE.md

This file provides guidance to Claude Code when working with code in this repository.

## Overview

**pylibkm** is a Python port of parts of NeuRLab's MATLAB toolbox `libkm`
(source of truth: `Z:\km_lab\libkm`). Currently ported: `libtimeseries`'s
`plot_timecourseMD.m` pipeline (data_type `'stream'`/`'stream_2D'` only --
`'timestamp'` is not implemented in the MATLAB MD version either, so it
isn't here), `plot_timecourse.m`'s non-MD sibling pipeline (`'timestamp'`,
`'stream'`, and numeric-covariate data types), and a slice of
`libpopulation`'s multi-session/population plotting (`plot_mpsths`,
`plot_mpsth_xneuron`, and their hard dependencies -- see `population.py`
below; see `demo/` for a worked example of all three). `libkm`'s other
subsystems (the rest of `libpopulation`, `libbigtable`, `libff`, `libss`
beyond what the MD pipeline needs, most of `libutil`) are not yet ported
-- porting "everything in libkm" is an explicitly staged,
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
    `load_tabular_dataset_info`, large-scale neuron PSTHs) and the
    `plot_barpair`/`plot_barpair_grp`/`split_axes` tail of Part 1 --
    separate subsystems, deferred to a future round (`asave_psth`/reload
    is already ported -- `psth_io.py`).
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
    `homogenize_psths`*, `nullify_psth`, `modify_psth`, `refine_psth`,
    `realign_psth`, `resample_psths`, `remove_empty`, `cat_tpsths`,
    `concatenate_tpsth`, `serialize_psths`, `serialize_single_psth`,
    `sort_psth_structs`, `select_representative_psths`,
    `sample_trials_psth`, `grp_psth_structs`, `cell2psths`, `tb2tpsths`,
    `tb2unitkey`, `psthstruct`, `psthstruct2rate`, `append_psth`,
    `combine_matfile` -- pure in-memory struct-manipulation functions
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
