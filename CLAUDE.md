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
`plot_mpsth_xneuron`, `plot_multiple_psths`, `plot_mpsths_foreach`,
`plot_combined_psth_raws`, `filter_psth`, `plot_mpsths_table`, and their
hard dependencies -- see `libtimeseries/population.py` below; see `demo/`
for a worked example of the first two), a slice of
`libbigtable`'s per-session result aggregation (`LoadPopulationData5Key.m`,
`SaveResults.m`, `StoreResults.m`, `LoadTuningCurves5Key.m`,
`MatchNeuron5Key.m`, and `transfer_beh_to_neurons.m` -- see `libbigtable/`
below), and a slice of
`libpopulation`'s nonparametric-stats-integrated plotting (bar/scatter/
histogram group comparisons, xy/line tuning-curve plots -- see
`libpopulation/` below). `libutil` (~150 files) has been fully surveyed
(see "Scope" below) -- almost none of it needed porting as a separate
module (the one exception being `fullfact_vararg.m`, a real dependency of
`protocol_specific/DARamping/` -- see below); what the survey *did*
surface was three real MATLAB-fidelity bugs in already-ported plotting
code, since fixed. `libss` (~20 files, state-space analysis) is now
fully ported too -- see `statespace.py`/`plotting.py`'s module-map
entries above and the `libss` Scope entry below (unusually, this round
was ported *ahead of* a confirmed real caller, at the user's explicit
request -- see that entry for the real-caller search that came up empty
and what's still unvalidated as a result). `libkm`'s other subsystems
(the rest of `libpopulation`, the rest of `libbigtable`, `libff`) are
not yet ported -- porting "everything in libkm" is an explicitly staged,
multi-round effort; check recent git history / conversation context for
what's next before assuming a given
`.m` file has no Python equivalent.

**`protocol_specific/`, `protocol_general/` and `analysis_general/` live in the
sibling repo `Y:\NeuRLab\gitroot\pybatchrun`, not here** (pylibkm holds only the
library). The paths below are relative to pybatchrun. `protocol_specific/`
(mirrors `Z:\km_lab\km_internal\protocol_specific\`) holds
Python ports of real lab analysis *scripts* that consume the `pylibkm`
library, as opposed to the library itself. Currently:
`protocol_specific/DARamping/pop_DA_GCaMP_ramping.py` (lines 1-433 of
the real `pop_DA_GCaMP_ramping.m` -- see its own module docstring for
exactly what's in/out of scope) and its one real dependency,
`get_training_days.py` (port of `GET_TRAINING_DAYS.m`); also
`pop_DASensor_ramping.py`, `pop_DA_Uncertainty.py`, and
`pop_DARamping_rev1.py` (lines 1-604 of the real
`pop_DARamping_rev1.m`, excluding 3D fiber-position histology at
421-519 and a standalone speed-profile simulation at 561-604 -- same
exclusion precedent as the other DARamping scripts; validated against a
live MATLAB MCP run: population loading, all 4 boolean cohort flags,
all 12 psth families, and both `plot_mpsths_table` batteries across 32
data tags match exactly). Porting `pop_DARamping_rev1.py` surfaced a
real bug in the first draft, not in MATLAB: the script computes two
similar-looking session-list variables from two separate
`get_datanames(cD/tD, 'all')` calls -- the narrow, un-expanded
`SessionOfInterest` (from `tD`) that `LoadPopulationData5Key.m` actually
requires, and a separate min:max range-expanded `CellOfInterest` (from
`cD`) that real MATLAB computes but never reads again. The port
initially applied the range-expansion meant for the unused
`CellOfInterest` to `session_of_interest` instead, silently admitting
every session between an animal's first and last tagged session rather
than only the sessions actually named in the batch spreadsheet -- this
inflated `aPD` from the real 780/375 (pre/post-filter) rows to
1067/587. Fixed by using `get_datanames(tD, "all")`'s session list
directly, no range-expansion. A follow-up round also matched this
script's rendered group colors to real MATLAB: `pop_DARamping_rev1.m`
sets a script-global `gP.cmap = gP.cs.autumn` (a red/orange/amber-toned
palette, confirmed via the MATLAB MCP tool by reading the live
workspace's `gP.cs.autumn` cell array) before every population-plotting
call in scope, which `get_cmap.m` picks up implicitly -- this port had
no equivalent mechanism and was silently falling back to
`colors.get_cmap`'s plain default palette. Fixed by adding an explicit
`cmap` kwarg to `plot_mpsths`/`plot_mpsths_table` (see
`libtimeseries/population.py`'s module-map entry above for
`resolve_cmap`'s dispatch rules) and passing `AUTUMN_CMAP` (the captured
`gP.cs.autumn` values) at all 5 real call sites in this script. **File organization rule**: a new file
corresponding 1:1 to a real `.m` file goes in that file's natural
mirrored location (`libkm`-tree files into the package structure below,
`km_internal\protocol_specific\...` files into pybatchrun's `protocol_specific/...`,
`km_internal\analysis_general\...` into pybatchrun's `analysis_general/`; note
`plotm_xsession.m` moved from there into `libkm\libtimeseries\` (HRK, 2026-12-17), so
its port is `libtimeseries/plotm_xsession.py` here); anything with no such correspondence goes in pybatchrun's
`protocol_general/` (e.g. `save_event_info.m`, the MATLAB helper that writes the
`*_eventinfo.mat` sidecars).

If you need MATLAB behavior for something not listed below, read the
corresponding `.m` file in `Z:\km_lab\libkm` rather than guessing -- this
port is partial and some of it intentionally deviates from the MATLAB
source (see "Known deviations" below).

## Open items for HRK to review (do not silently resolve)

- **`realign_psth` trigger lands at x = -2 bins, not 0.** Root cause is
  `km_internal/analysis_general/array2array_fixwin.m` (`off = nLen - tEvent`). HRK chose
  (2026-11-23) to keep MATLAB's behaviour in Python for now and decide later whether to
  fix both sides. Don't change `psth_ops.array2array_fixwin` without asking.
- **`test_psth(..., 'peak_time')` reports the peak one bin late** (`x(idx_win_start + p)`
  with 1-based `p`). Kept in `psth_stats.test_psth` to match MATLAB; HRK to decide.
- **`modify_psth` 'cropright'** is broken in MATLAB itself; Python raises
  `NotImplementedError`. Same list is shown at the top of `PORTING_STATUS.md`.

- **Decided (HRK, 2026-12-14): the legacy 4-part-key loaders are NOT ported.** `LoadPopulationDataKey`,
  `LoadTuningCurves`, `LoadTuningCurvesKey`, `MatchNeuronKey`, `ReadCellData`, `ReadCellDataByHeaders`,
  `ReadDataFileHeader` exist only as stubs in `libbigtable/legacy_4key.py` that raise
  `NotImplementedError`. Don't port them; use the 5-key versions.

- **Decided (HRK, 2026-12-14): `append_psth` and `save_key` are NOT ported** (legacy save format). Stubs
  `libtimeseries.psth_io.append_psth` / `libbigtable.table_utils.save_key` raise `NotImplementedError`.

- **Rule (HRK, 2026-12-15): never silently ignore a MATLAB option.** A ported function that lacks some of
  its MATLAB options takes `**unported` and calls `libtimeseries/_unported.py:raise_if_unported` with a
  tuple of the MATLAB-only option names: those raise `NotImplementedError`, any other unknown name raises
  `TypeError`; unsupported values of a ported option (e.g. `plot_type`) raise too. Done for
  `plot_timecourse`, `compute_rate`, `plot_mpsths`, `plot_mpsth_xneuron`
  (`tests/libtimeseries/test_plot_timecourse_options.py`). Doing this found `plot_mpsths` silently
  skipping MATLAB's default `test_diff=1`; now ported and validated (`ref_mpsths_testdiff.mat`). An option
  that is a no-op in MATLAB itself (e.g. `plot_mpsth_xneuron`'s `smooth_win`) may be accepted and ignored,
  with a comment. Apply this to every new or revisited port.
  Audit 2026-12-17 (`tests/test_unported_options_errors.py`): an AST scan for unchecked `**kwargs`,
  accepted-but-unread parameters and string options with no rejecting branch found and fixed:
  `setfig` ignored `orient_f` (now ports get_panel_layout.m, all orients, `ref_panel_layout.mat`);
  `plot_psth_xcorr` dropped `grp` (now `avg_grp`); `load_population_data` silently skipped a
  directory `summary` (per-unit branch, now raises); `plot_bargrp eb_type`, `plot_scatter grp_zscore`,
  `compute_avggrp estimator`, `ts2feature mode` now reject unknown values (the last three are silent in
  MATLAB); `cluster_psths` lost its unused Python-only `ax`. Every other unread parameter is a
  documented MATLAB no-op. Re-run such a scan after each port round.

## Porting status

`PORTING_STATUS.md` lists every MATLAB file in `libtimeseries`/`libpopulation`/`libbigtable`
with its Python function, porting level (full/partial/not ported), and the test file that checks it.
Update it whenever a port round adds or changes a function. Tests live in `tests/<lib>/`;
shared MATLAB fixtures stay in `tests/fixtures/`.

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
  (histogram-based PSTH via `ts2array`). Round 4 added `ts2trials`, `ts2feature`,
  `stream2cell`, `stream2rate_md` (`tests/libtimeseries/test_rate_round4.py`,
  `ref_rate_round4.mat`). `stream2cell.m`'s default `@mat2cell` errors in current
  MATLAB, so Python's default returns the raw segment.
- Round 5 (`tests/libtimeseries/test_round5.py`): `population.py` got `unitkey2str`,
  `grp_psth_structs` (checked on the 299 real demo lick psths, all group types; group names
  keep MATLAB's NaN look, e.g. `m27s10rNaN`) and `plot_mpsth_xgrp` (axis_type='new' only);
  `psth2rate.py` got `psth2tuningfunc` and `psths2array`; new `libutil/remap_array.py`.
  `pop_JAWS_test.m`'s data file (`Z:\Analysis\2001\...`) no longer exists.
- Round 6 (`tests/libtimeseries/test_round6.py`, `ref_round6_fp_events.mat`):
  `plot_timecourse.plot_events` (axes kind from `ax.get_gid()`, 'psth' vs raster, in place
  of MATLAB's Tag), new `plot_utils.py` (`plot_linesep`, `color_legend`) and
  `field_potential.py` (`plot_field_potential`; MATLAB `prctile` = numpy `method='hazen'`).
  Also fixed `plot_events_on_raster` hiding the wrong trial's row when a trial's group is NaN.
- Round 7 (`tests/libtimeseries/test_round7.py`, `ref_round7.mat`): `psth_stats.py`
  (`test_psth`, `roc_n`, `roc_signif_test`; not named `test_psth.py` so pytest won't collect it --
  import it as a module in tests, a bare `test_psth` name would be collected as a test),
  `fit_psth.py` (`fit_psth`, `compute_gof`), `population.plot_psth_xcorr` + `corr_pairwise`
  (MATLAB `corr` gives p = 1 on the diagonal). `test_clusters` not ported (needs unported
  cluster_psths options).
- Round 8 (`tests/libtimeseries/test_round8.py`, `ref_round8.mat`): `psths2rocarray` (MATLAB flattens
  each `roc_val` condition after condition), `load_psth_files` (`psth_io.py`, wraps `combine_psths`),
  `plot_mpsth_xneuron_trials` ('psth' only), `resample_psths` (mean+/-SEM plot only, no
  use_this_psth raster), `draw_errorbar(..., 'patch_tp')`. Only `append_psth` (legacy save) and
  `test_clusters` remain unported among libtimeseries real-caller files.
- Round 9 (`tests/libpopulation/test_round9.py`, `ref_round9.mat`): `libpopulation/grouping.py` got
  `grp2cols`, `mgrp2idx`, `normalize_by_grp` (MATLAB itself errors, open item 5 in PORTING_STATUS.md),
  `get_session_filter`; `xy_plots.py` got `plot_mxmygrp`.
- Round 10 (`tests/libbigtable/test_round10.py`, `ref_round10.mat`, `ref_round10_writedata.txt`): new
  `libbigtable/table_utils.py` with `write_data` (WriteData.m; dlmwrite rows are %.5g with \n, header \r\n),
  `generate_header`, `tc2array`, `pd2tb` (cell grid only), `add_pcd_col` (returns a new PopulationData),
  `save_table` (names + values, via store_results). Legacy 4-key/old-format loaders still unported.
- Round 11 (`tests/libtimeseries/test_round11.py`, `ref_round11.mat`; for the DARamping script ports
  in pybatchrun): `psth2rate` 'peaktime'/'peak', `plot_psma`/`plot_mpsths` `tag_grp` and
  `individual_events`, `libpopulation.stats.partialcorr`, `plot_scatter` `grp_lim`, `plotsqscatter`
  default range via setlim.m, `compute_avggrp` leaving pBaseDiff NaN when no sample equals a scalar
  `x_base` (Python used to crash), and `plot_timecourse(use_this_psth=psth)` (rate_rsp form only), which
  enables `plot_mpsth_xneuron`/`plot_mpsth_xneuron_trials` `plot_type='both'` (setpanel/gnp pages:
  column-major, new figure every n_row*n_col). MATLAB's own `plot_mpsth_xneuron(...,'both')` crashes
  (passes an axes as `parent_panel`) and `plot_mpsth_xneuron_trials`'s 3rd output is a 0x2 handle array,
  not psths; Python returns the recomputed psths (checked against MATLAB compute_avggrp, 1e-15).
  Gotcha found porting DARMP_*_PLOT_SESSION.m: `[pPair pRef] = plot_barpair(...)` binds grp_means/grp_sem,
  not p-values -- keep MATLAB's names but store the means/SEMs.
- Round 12 (`tests/libpopulation/test_round12.py`, `ref_round12.mat`; for `pybatchrun`'s
  `protocol_specific/DARampingSU/pop_DARampingSU.py`, validated section by section against a live
  MATLAB run -- 35/35 deterministic values identical): `regress_perp`, `plotsqscatter_hist`,
  `plot_scatter`/`plotsqscatter` `cmap`/`show_regress_ci`/`grp_zscore` and per-group marker shapes,
  `resample_psths` rewritten onto `plot_timecourse(use_this_psth)` with `cmap`, `psth2rate(trial_data=True)`,
  `plot_timecourse` `grp_xlim`. Bugs found: `brighter.m` is `0.2 + 0.8*v` per step (the port used 50%);
  `is_sk_member` must not match an empty pattern (MATLAB `regexp(x,'')` is empty, Python `re.search`
  matches everything -- this inflated a filtered population from 174 to 1114); `filter_psth_group`
  now filters `psth.event` rows too; `dict_to_psth` keeps a one-group `roc` as a row; parula draws NaN
  in its lowest colour like `imagesc`; `load_tabular_dataset_info` strips leading whitespace like
  `textscan`. MATLAB-session gotcha: other copies of `plot_timecourse`, `compute_avggrp`, `plot_psma`,
  etc. (Adam's folders, `Y:\NeuRLab\protocol_general`) shadow libkm on the MCP path -- add
  `genpath('Z:\km_lab\libkm')` with `-begin` (excluding deprecated/.git/private) before validating.
- Round 13 (`tests/libtimeseries/test_round13.py`, `ref_round13.mat`; `tests/libff/test_libff.py`,
  `ref_libff.mat`; MATLAB scripts in `validation/demo/matlab_scripts/make_ref_*.m`): every remaining
  `plot_mpsths` option (avg_grp, grp_order_only, sort_by_grp, pct_basediff, use_subgrp_psths, ...;
  `homogenize_psths(use_subgrp_psths)`, `get_mpsths_events(check_event_timing)`, `plot_psma`
  `auto_filter_x`/`color_event_by_grp`), `plotsqscatter(test_type='par')` (paired ttest), and the new
  `libff/` package (photometry preprocessing; demo `demo/demo_photometry_preprocessing.py`). Found:
  `plot_psma`'s legend is in group order with `ginfo.unq_grp_label` text (Python used sample-count order
  and gname). plot_scatter/plot_histgrp/plot_histsig have no `test_type` in MATLAB; plot_barpair_grp
  declares it but never reads it. New packages need `pip install -e .` again (setuptools package list).
- Scatter style (`tests/libpopulation/test_scatter_style.py`, `ref_scatter_style.mat`, `ref_linspecer.mat`;
  `validation/demo/matlab_scripts/make_ref_scatter_style.m`, `render_scatter_refs.m`): `plot_scatter`
  now draws gscatter-style marker lines exactly as plot_scatter.m picks them -- 1 group: black '.' 14/8/3;
  2-column grp with nGrp<10 (nGrp counts groups x columns): shape+size from column 1, colour letter from
  column 2 (MATLAB letters mapped to full RGB, 'g' is [0 1 0]); otherwise `get_cmap(nGrp)`, size 9, shapes
  'v*xo...' for 3<nGrp<12 else '.'. MATLAB draws '.' at 1/3 MarkerSize, matplotlib at 1/2 (2/3 factor).
  `colors.get_cmap` now ports `linspecer` (km_export) for n>5 -- it used an HSV stand-in. Lesson: the old
  `matlab_pf_*`/`matlab_bt_p0[367]` references had been rendered with a leftover `global gP.cmap`
  (DARamping's autumn palette) set in the MATLAB session; clear `gP` before rendering references.
  `Y:\NeuRLab\protocol_general\plot_scatter.m` is a different variant ('o' size 3, filled/hollow) that
  shadows libkm when that folder is first on the path.
- `plot_mpsths` title (HRK, 2026-12-26; same in MATLAB's plot_mpsths.m / count_mpsths_n.m): `title_style='detail'` (default)
  adds a first line '8 mice, 8 datasets, 991 trials' above MATLAB's n=/nHo=/nTot= line; `'simple'` gives
  that line alone (default in `plot_mpsths_foreach`). Counts come from `population.count_mpsths_n` (averaged psths only; trials = sum of
  `n_grp`, once per animal+session+run). Tests: `tests/libtimeseries/test_mpsths_title.py`.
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
  example and MATLAB-vs-Python visual comparison. Also `plot_mtimecourses`/
  `plot_neuron_psths` -- previously deferred ("gated on `plot_timecourse`'s
  `use_this_psth` raster-reuse path," see Scope below) until a real caller
  (`demo_analyse_state_space.m`'s final cell, via `libtimeseries/probe_recording_sample.mat`)
  turned out not to actually need that path at all for its own real call. Ported
  as a simplified matplotlib-grid layout (one `plot_timecourse` call per data
  stream, auto-paginating into a new figure every `n_row*n_col` streams -- same
  `setpanel`/`gnp`-replication precedent as `population.py:plot_mpsths_table`,
  not a literal `panel`-toolbox port) -- see their own docstrings for exactly
  what's excluded (`xdist`, `n_per_plot>1`, cosmetic tick/margin cleanup).
- `psth_io.py` -- PSTH persistence: `save_psth` (port of `asave_psth.m`),
  `load_psth` (Python equivalent of MATLAB's plain `load(fpath)`),
  `load_psth_fpaths` (port of `load_psth_fpaths.m`: load+combine a list of
  files), and the `psth_to_dict`/`dict_to_psth`/`dict_to_psth_md` conversion
  helpers between `Psth`/`PsthMD` and the MATLAB-`.mat`-compatible dict
  representation. Files round-trip with real MATLAB in both directions
  (verified manually against `Z:\km_lab\libkm`'s actual `asave_psth.m`) --
  see "Scope" and the persistence-specific notes below for the `.mat`
  format and reliability decisions behind this module.
- `psth_ops.py` -- in-memory psth-struct edits: `modify_psth` (every op except
  `cropright`, which is broken in MATLAB itself), `nullify_psth`, `refine_psth`,
  `realign_psth` (keeps MATLAB's -2-bin trigger offset from `array2array_fixwin`),
  `sample_trials_psth`, plus helpers `find_closest`/`array2array_fixwin`. Fields are
  classified by shape exactly as MATLAB's `fieldnames` loops do; 1D `x` is treated as a
  MATLAB row vector and every other 1D field as a column. Tested against
  `tests/fixtures/ref_psth_ops.mat` (`tests/libtimeseries/test_psth_ops.py`).
  Round 2 added `serialize_single_psth`/`serialize_psths`, `filter_psth_group`,
  `homogenize_psths_x`, `filter_psth_by_n`/`filter_psth_by_cond`, `print_psths_info`,
  and `combine_psths` (port of `combine_matfile.m`, `analysis_root` passed explicitly
  instead of the `gC` global). `filter_psth_group`+`combine_psths` were checked against
  real MATLAB on the 299 demo lick psths (`test_psth_ops_round2.py`). `_matlab_colon`
  mimics MATLAB's ulp-level `a:step:b` endpoint tolerance -- a loose tolerance gives one
  extra point vs MATLAB for steps like 0.0100000000000000089.
  Round 3 added `cat_tpsths` (checked on real demo lick/loc psths, both `x_by` modes),
  `tb2tpsths` (2D lists instead of MATLAB tables) and `eval_psths` (takes a Python
  callable -- MATLAB code strings can't be evaluated). `population.homogenize_psths`
  now also takes a list (MATLAB cell, names `r1..rN`, order kept) and `repack=False`
  (invalid slots become None), which `cat_tpsths` needs.
- `population.py` -- multi-session/population plotting (`libpopulation`'s
  `plot_mpsths.m`/`plot_mpsth_xneuron.m` and their hard dependencies):
  `str2unitkey5` (unit-name -> `[mid,sid,rid,tid,uid]` parsing),
  `sort_psth_structs`, `adjust_psth_range` (including `adjust_anyway=True`
  -- see "Known deviations" below for a real MATLAB bug this doesn't
  reproduce), `homogenize_psths` (x-range intersection +
  most-common-`n_grp` selection across a `dict[str, Psth]` "cPSTH";
  `use_subgrp_psths` still not ported -- confirmed dead code, see "Scope"),
  `get_mpsths_events` (aggregates `Psth.event` across many psths via
  nanmedian/nanstd), `set_mpsth_titles`, `plot_continuous_array` (thin
  wrapper reusing `plot_timecourse.py:image_continuous_array`), `plot_mpsths`
  (`plot_type` `'line'`/`'image'`, `individual_psths`, `base_lim`,
  `event_header`, `adjust_x_anyway`), `plot_mpsth_xneuron` (`plot_type='psth'`
  only -- see "Scope" below), `remove_empty`, `cell2psths`,
  `combine_psth_trials` (scoped to what `plot_combined_psth_raws`'s real
  callers exercise -- see "Scope"), `plot_multiple_psths` (thin
  `cell2psths`+`plot_mpsths` shim), `plot_mpsths_foreach` (splits a `cPSTH`
  by subject/session, one overlaid `plot_mpsths` call per subset),
  `plot_combined_psth_raws` (lives here rather than `plot_timecourse.py`
  despite using `image_continuous_array` -- `population.py` already
  imports from `plot_timecourse.py`, so putting it there would be
  circular), `filter_psth` (AND-combines dataname-list/regex/numeric-
  unitkey/bool-mask filters against a `cPSTH`, via `is_sk_member`/
  `is_uk_member` -- imported from `libpopulation.grouping`, an unusual
  "backwards" `libtimeseries`-depends-on-`libpopulation` direction that
  faithfully matches real MATLAB's own `filter_psth.m` dependency, not a
  layering mistake; safe since `libpopulation/grouping.py` itself has no
  `libtimeseries` import, so it isn't circular), `plot_mpsths_table`
  (battery-of-PSTHs plotter, one column per data tag, one row per psth
  dict -- see its own docstring for the MATLAB `setpanel`/`gnp`
  auto-pagination it replicates and the real return-value quirk it
  preserves rather than "fixes"). `plot_mpsths`/`plot_mpsths_table` both
  take an optional `cmap` kwarg, threaded down to `colors.resolve_cmap`
  -- the explicit-parameter equivalent of a real caller's script-global
  `gP.cmap` override (`libutil/get_cmap.m` reads `global gP` directly;
  real DARamping-family scripts routinely set `gP.cmap = gP.cs.autumn`
  or similar right before a population-plotting call, which every
  downstream `get_cmap(n)` picks up implicitly). Pass a `dict[int,
  array-like]` (MATLAB's cell-indexed-by-n_color case), a fixed `[n,3]`
  array, or a callable (MATLAB's function-handle case, e.g. `@hsv`) to
  match MATLAB's rendered colors instead of `colors.get_cmap`'s plain
  default palette -- see `resolve_cmap`'s own docstring for the exact
  dispatch/fallback rules (mirrored from `get_cmap.m` line-by-line) and
  `protocol_specific/DARamping/pop_DARamping_rev1.py`'s `AUTUMN_CMAP`
  for a real, MATLAB-workspace-confirmed example. MATLAB's `cPSTH` (struct-of-named-psths)
  is a plain `dict[str, Psth]` here, same representation `psth_io.py`'s
  loaders already return. See "Scope" below for what's deliberately not
  ported out of this category, and `tests/libtimeseries/test_population.py`/`demo/` for
  validation.
- `statespace.py` -- `tcn2ss`/`ss2tcn` (careful: `order='F'` reshapes, to match MATLAB column-major semantics) and `analyze_state_space` (z-score, pairwise/Euclidean/Mahalanobis distance, RSA, PCA). `analyze_state_space(plot=True)`/`analyze_state_space_tnc(plot=True)` draw MATLAB's two figures (`plotting.plot_state_space_population`/`plot_state_space_tnc_population` + `plot3_tcn`), returned as `fig_pop`/`ax_traj`; `plot_timecourse_md` uses this like `plot_timecourseMD.m` does. Off by default so numeric callers stay figure-free. MATLAB parity details: the Mahalanobis baseline fit drops NaN rows like `fitgmdist`, a one-condition RDM is 1x1, and the Euclidean-distance colours default to `cool` where MATLAB errors without `traj_cmap` (`tests/libss/test_statespace_plots.py`). Also the rest of `libss` (`tnc2ss`, `tcn2tcn`, `tntr2tnc`, `psth2ss`, `analyze_state_space_trials`, `analyze_state_space_orig`, `analyze_state_space_tnc`, `TrialBuffer`/`init_trial_buffer`/`append_tn`, `WelfordAccumulator`/`init_welford_accumulator`/`inc_update_tnc`, `cluster_psths`) -- ported ahead of a confirmed real caller, see the `libss` Scope entry below for why and for what's NOT yet validated. `analyze_state_space_orig` is a thin wrapper around `analyze_state_space` itself (confirmed exact numeric equivalence for every field the predecessor actually computes -- see its own docstring). `analyze_state_space_tnc` is now a real, standalone port, NOT a wrapper -- an earlier wrapper version got `pca_explained` right but `rdm`/`pairwise_dist` wrong; see the `libss` Scope entry below for the real-MATLAB-comparison story. `append_tn`/`inc_update_tnc` replace real MATLAB's script-global `gPopRsp` accumulator (`global gPopRsp`) with explicit `TrialBuffer`/`WelfordAccumulator` dataclasses threaded through each call, same "no ambient MATLAB globals" treatment as `gP.cmap` elsewhere in this port. `cluster_psths` (PCA + k-means population clustering, port of `libtimeseries/cluster_psths.m` despite living here -- matches that file's own "See also analyze_state_space, psth2ss, TCN2ss, ss2TCN" cross-reference) is scoped to what its one real caller (`demo_analyse_state_space.m`'s final cell, via `plot_neuron_psths`) actually exercises: `dimred='pca'`, `cluster_methods='kmeans'` (real MATLAB `return`s right after this section when set, making the hierarchical-tree/t-SNE tail genuinely dead code for every real call found) -- see its own docstring for the full exclusion list and why real-MATLAB parity for this one specific function couldn't be checked this round. All of `cluster_psths`'/`demo_analyse_state_space.py`'s `imagesc`-equivalent heatmaps (population response, RDM, reconstructed data, PCA `|coef|`) use `colors.get_parula_cmap()`, not a matplotlib built-in -- caught via direct user review against the artifact (an early draft used `cmap="viridis"` for these, a real, visible color-scheme mismatch against real MATLAB's default `imagesc` colormap), same fidelity requirement `image_continuous_array` already enforces elsewhere in this project.
- `plotting.py` -- `plot_raster_image` + `plot_psma_md` (nNeuron==1), `plot_mxmygrp_tr` + `plot_two_neuron_trajectory` (nNeuron==2), `plot3_tcn` (nNeuron>2, PCA trajectory). Also `plot_tcn` (2D predecessor of `plot3_tcn` -- real MATLAB's own doc comment says "Please use plot3_TCN instead"), and the trajectory-animation family:
  - `animate_plot3_tcn`/`animate_plot_tcn` -- non-interactive, auto-play-once ports of `plot3_TCN.m`'s `travel_3D`/`plot_TCN.m`'s own frame loops as real `matplotlib.animation.FuncAnimation` objects (a moving `hTraveler`/`hTraveler3` marker + elapsed-time title update, `frame_step` defaulting to real MATLAB's own `round(nTime/500)` minimum-1 stride). `save_output`'s `VideoWriter` MP4 export is covered directly by `.save('out.mp4'/'out.gif')` on the returned `FuncAnimation` -- confirmed working end-to-end for both formats; GIF via the bundled `pillow` writer needs no extra setup, MP4 needs an `ffmpeg` binary (either on `PATH`, or install the optional `video` extra -- `pip install -e .[video]`, bundles a static `ffmpeg` via `imageio-ffmpeg` -- and set `plt.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()` once at startup).
  - `animate_plot3_tcn_interactive`/`animate_plot_tcn_interactive` -- button-driven ports of `plot3_TCN.m`'s real Travel/Pause/Resume `uicontrol` buttons (`plot_TCN.m` itself has no such buttons -- its 2D sibling here is added for API symmetry only, modeled on the 3D one). Real MATLAB's Pause/Resume uses `uiwait`/`uiresume` relying on MATLAB's reentrant callback dispatch during `drawnow`/`pause` -- no literal Python equivalent exists, so this instead uses matplotlib's own idiomatic play/pause primitive (`figure.canvas.new_timer`, started/stopped from `matplotlib.widgets.Button` click handlers) to reproduce the *same user-facing behavior* (Travel restarts from frame 0 even if paused mid-way; Pause halts; Resume continues without restarting) rather than the unportable mechanism -- same "implement the intended behavior" standard as everywhere else in this port. Needs an interactive backend to actually see the buttons respond (inert-but-constructible under `Agg`, same as MATLAB's own `uicontrol` with no display attached). Returns `fig`, with the `Button`/timer objects kept alive as `fig._pylibkm_widgets` (matplotlib GCs unreferenced widgets, same footgun as `FuncAnimation`).
  - `plot_TCN.m`'s own dead/orphaned `travel_3D` nested function (never wired to any button in that file, unlike `plot3_TCN.m`'s real one) is correctly not replicated.
- `timecourse.py` -- `plot_timecourse_md`: the orchestrator; dispatches plotting by neuron count

Call `plot_timecourse_md(data_type, ts_resp, trigger, trial_start, trial_end, grp, ...)` as the main entry point; it returns a `TimecourseMDResult(psth, state_space, axes)`.

`libbigtable/`: a separate top-level package (mirrors the MATLAB folder
layout), not part of `libtimeseries` -- see "Scope" below for the full
in/out list and design rationale.
- `population_data.py` -- `load_population_data` (port of
  `LoadPopulationData5Key.m`, redesigned as a function -- see "Known
  deviations" below), `read_cell_data_key` (port of `ReadCellDataKey.m`,
  an internal helper -- its `nkey5` parsing now uses `extract_unit_info`,
  not `str2unitkey5`; see "Known deviations" below for why this changed),
  `extract_unit_info` (port of `ExtractUnitInfo.m`, the legacy TT/FP/
  BlackRock-quirk-aware parser -- previously judged unnecessary since
  current `.dat` files "already match `str2unitkey5`'s format", until a
  real DARamping population-analysis run hit a real file that didn't),
  `save_results` (port of `SaveResults.m`), `store_results` (port of
  `StoreResults.m`, `ONE_FILE` mode only -- see "Scope" below for why
  `KEY_FILES`/`PER_HOST` aren't ported), `transfer_beh_to_neurons` (port
  of `transfer_beh_to_neurons.m`: copies non-key columns from each
  behavior row onto every row sharing its `(mid,sid,rid)`, typically
  neuron rows -- see its own docstring for a real MATLAB
  NaN-is-truthy-in-`any()` quirk it replicates).
  `load_population_data` builds one big `PopulationData.apd` array
  (`[entity, feature]`, first 5 columns always unitkey5) across many
  per-session `.dat` result files -- `libbigtable` depends on
  `libtimeseries` for `str2unitkey5` elsewhere in this port (e.g.
  `tuning_curves.py`), same as MATLAB's own `libbigtable` depends on
  `libpopulation`'s `str2unitkey5.m`.
- `tuning_curves.py` -- `load_tuning_curves_5key` (port of
  `LoadTuningCurves5Key.m`, redesigned as a function like
  `load_population_data` -- see "Known deviations" below for a real bug
  in the MATLAB source this deliberately doesn't reproduce). Builds
  `TuningCurveData.cell` (MATLAB's `cTC`, a `[unit, result]` **cell**
  array of opaque per-unit `.mat` contents -- structs or numeric arrays,
  never interpreted) + `.unitkey` (`TCunitkey`) from **per-unit** `.mat`
  files (one file per unit, e.g. `m27s10r1.mat`/`m27s10r1_TT4_01.mat`),
  unlike `load_population_data`'s per-subject accumulated files. Only the
  single-`.mat`-variable-per-result mode is ported (`TuningCurveSpec.mat_info`
  is required) -- see "Scope" below. Also `match_neuron_5key` (port of
  `MatchNeuron5Key.m`): unions a `PopulationData.apd`'s and a
  `TuningCurveData.unitkey`'s 5-keys, NaN/`None`-padding rows present on
  only one side -- ties the two dataclasses together, the natural home
  for it. `DistributeNeuronMap.m` (MATLAB's line immediately before this
  one) is a confirmed no-op for any config that never registers a
  `containers.Map`-valued `TCMatInfo` result -- see
  `match_neuron_5key`'s docstring; not called anywhere in this port.
- `tabular_dataset.py` -- `load_tabular_dataset_info`/`get_datanames`/
  `get_datanames_col` (ports of the identically-named `.m` files;
  `trim2table.m` isn't a separate function here -- see "Scope" below).
  `load_tabular_dataset_info` parses a lab-maintained `.tsv`/`.csv`
  "which sessions belong to which protocol" spreadsheet into a
  rectangular `list[list[str]]` grid (no MATLAB `table` object -- see
  "Known deviations" below for why that's a safe simplification, not a
  scope cut). `get_datanames` (row-oriented: tags down column 0, animal
  ids across row 0) and `get_datanames_col` (columnar: tags across row 0,
  animal/session ids down column 0) both resolve a data-tag search
  (single regex string, the `'all'` keyword, or a list of tags to
  combine) into a flat list of dataname strings (e.g. `'m27s10r1'`) plus
  per-animal session-id groupings, reusing
  `libtimeseries.population.str2unitkey5` the same way
  `population_data.py`/`tuning_curves.py` do.

`libutil/`: a separate top-level package (mirrors the MATLAB folder
layout). Previously scoped as needing no module at all (see "Scope"
below -- everything real was either inlinable elsewhere or had no real
caller). `fullfact_vararg.m` was the first genuine exception: a real
dependency of `protocol_specific/DARamping/`'s `VS_FILT`/etc.
construction. `split_axes.m` is a second: a real MATLAB subplot-position-
splitter (subdivides an existing axes' bounding box into an h x v grid of
new axes) that an earlier round wrongly called "purely cosmetic" and
approximated ad hoc per call site (e.g. `pop_DASensor_ramping.py`'s
`fig_beh`/`fig_rs2`/`fig_rs3` each built their own flat, uniform
subplot grid instead) -- a real, visible layout bug caught by direct user
review against MATLAB's own panel layout (two panels MATLAB stacks
tightly inside one grid cell's footprint were instead rendered as two
separate full-size grid cells). Now properly ported.
- `fullfact_vararg.py` -- `fullfact_vararg` (full factorial/Cartesian
  product of 1D arrays). MATLAB's `fullfact` varies the *first* argument
  fastest, confirmed empirically -- the opposite of Python's
  `itertools.product` default ordering, so the port reverses args going
  in and reverses columns coming back out.
- `split_axes.py` -- `split_axes(ax, h=1, v=1, p_gap=0.1)`: splits `ax`'s
  bounding box into an `h` (columns) x `v` (rows) grid of new axes with a
  `p_gap` fraction of gap between them, matching MATLAB's exact position
  formula (`linspace` over the original axes' x/y extent, width/height
  scaled by `1-p_gap`). Returns a `[v, h]` object array with row 0 = the
  *bottom* row (MATLAB's Y-position-from-bottom convention, not visual
  top-to-bottom) and `[0, 0]` reusing the original `ax` object
  (repositioned), matching real MATLAB's `ax(1,1) = orig_ax`. Used by
  `pop_DASensor_ramping.py`'s `fig_beh`/`fig_rs2`/`fig_rs3` sections,
  which each carve a `setfig(3,3,...)`-equivalent 3x3 grid into cells,
  some of which are further `split_axes`-subdivided (matching real
  MATLAB's `gna`/`split_axes` idiom exactly, cell by cell) -- callers
  must skip `fig.tight_layout()` afterward, since it would silently
  override the manually-computed split positions.

`libpopulation/`: another separate top-level package (mirrors the MATLAB
folder layout) -- nonparametric-stats-integrated plotting. See "Scope"
below for the full in/out list and the "Known deviations" section for the
`signrank`/`ranksum` exact-vs-approximate threshold finding and other
design decisions.
- `grouping.py` -- `cols2grp` (port of `libutil/cols2grp.m`: matrix-to-
  grouped-column reshaper), plus internal `grp2idx`/`grpstats` helpers
  replacing MATLAB Statistics Toolbox functions of the same name (numeric
  groups only; `grpstats` supports `'mean'`/`'sem'`/`'std'`/`'numel'`/
  `'median'`/`'gname'`/a callable). Also `is_sk_member`/`is_uk_member`
  (real `libpopulation` files, ported here for the same
  fits-thematically reason as `cols2grp`) -- regex-based dataname
  filtering and NaN-wildcard unitkey5-array membership testing,
  respectively; `is_uk_member` is used pervasively in real `km_internal`
  population scripts for `aPD` row-filtering.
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
- See `tests/libpopulation/test_population_plots.py`/`demo/demo_population_functions.py`/
  `demo/demo_population_analysis_framework.py`'s `main_plotting_cells` for validation.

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
- **`compute_avggrp.m`'s (the non-MD sibling of `compute_avggrpTNC.m`) `test_diff`/`pDiff`/`pBaseDiff`
  is now ported** -- `signrank`/`ranksum`/`kruskalwallis` (nonpar) and `ttest`/`ttest2`/`anova1` (par),
  both `btw_grp_test='unpaired'`/`'paired'`, matching real MATLAB's exact
  `resample_start_idx:nSkip:nTime` sparse-testing stride (only every ~0.1s by default, not every
  timepoint) -- see `avggrp.py`'s `_compute_test_diff`/`compute_avggrp` docstrings for the precise
  per-branch dispatch. `signrank`/`ranksum`/`friedman_test` already existed in
  `libpopulation/stats.py` (ported for `test_same_dist.m`/`plot_barpair.m`) and are reused directly;
  `kruskalwallis`/`ttest_1samp`/`ttest_paired`/`ttest2`/`anova1` are new thin wrappers added there,
  same "shared MATLAB-parity statistical primitives" home. `plot_timecourse.py`'s `plot_psma` now
  draws the resulting significance markers too (`mark_diff=True` by default, matching real MATLAB) --
  gray filled squares for `pDiff<0.05` (between-group), per-group colored staggered squares for
  `pBaseDiff[i_g]<0.05` (vs. baseline). `plot_timecourse()`'s own `test_diff`/`test_type`/
  `btw_grp_test`/`x_base`/`mark_diff` kwargs forward through to both.
  **Ported 2026-12-15**: `anova_rm` (paired + par + >2 groups), `FDR` (Benjamini-Hochberg
  `fdr_bh`, 'pdep', on each pBaseDiff row and on pDiff, NaNs counted in m like MATLAB), and
  `roc`/`roc_base_grpid` (`auROC`; `plot_timecourse(roc=2)` overlays it on a twin y-axis). These
  three live in `km_export` (`anova_rm.m`, `fdr_bh.m`, `UchidaLab/NeuronClusteringTools/auROC.m`),
  not libkm; Python versions are in `libpopulation/stats.py` (`anova_rm`, `fdr_bh`, `auroc`).
  Validated in `ref_anovarm_fdr_roc.mat` (all within 3e-13). **Still NOT ported**:
  `test_timediff` (3-way `anovan`, `p2` stays `NaN`). **Validated against real MATLAB (2026-12-15)**:
  `tests/libtimeseries/test_testdiff_vs_matlab.py` / `ref_testdiff.mat` (demo cases 04 'stream' and 14
  position covariate, `sample_session.mat`) -- pDiff/pBaseDiff match to ~1e-14 with identical NaN
  pattern. This caught two bugs: `plot_timecourse` did not pass MATLAB's `test_bin=10`
  (plot_timecourse.m:84) to `compute_avggrp`, so the wrong timepoints were tested; and
  `signrank` returned NaN (scipy, N>15) where MATLAB returns p=1 for all-zero differences.
  The par/paired branches are validated too (`ref_testdiff_variants.mat`: real `sample_session.mat`
  rate_rsp through `compute_avggrp.m` -- anova1, ttest2, ranksum, paired signrank, paired ttest,
  friedman; all match to ~1e-13). MATLAB's `plot_timecourse.m` never passes `btw_grp_test`, so
  paired is reachable only via `compute_avggrp` directly; MATLAB's 3-group paired branch crashes
  (`compute_avggrp.m:214`) unless every trial has a group.
- `plot_timecourse.m`'s raster+PSTH plotting **is now ported** (`plot_timecourse.py`,
  covering `data_type` in `{'timestamp', 'stream', numeric-covariate}`), including the
  significance overlay above. Still not carried over:
  - `grp` as a MATLAB `table`/`ginfo` object -- only plain vectors, boolean vectors,
    and 2D arrays (secondary sort columns) are supported. A table-grouped call is
    functionally identical to the equivalent vector-grouped call (the table only adds
    a label), so nothing is lost by using a vector instead.
  - `stream_2D`/`stream_lineplot` plotting branches, `psth_type='hist'`, the `lick`
    raster overlay option, `use_this_psth` reuse.
  - `mark_group_on_plot.m`'s linked-overlay-axes machinery is simplified to drawing
    directly on the raster axis (matplotlib doesn't need MATLAB's separate-axes
    workaround for this).
  - See `demo/demo_timecourse_data_analysis.py` and its MATLAB-vs-Python visual
    comparison for what's been verified to match.
- **Part 2 of `demo_timecourse_data_analysis.m`** (multi-session population
  plotting) is **now ported** (`population.py`: `plot_mpsths`,
  `plot_mpsth_xneuron`, `plot_multiple_psths`, `plot_mpsths_foreach`,
  `plot_combined_psth_raws` + hard dependencies), with the following
  intentionally not carried over -- a real-caller search across all of
  `Z:\km_lab\km_internal` (not just `libkm` itself) plus full source
  reads sorted the remaining `plot_mpsths`-family siblings into three
  buckets:
  - **Confirmed dead/orphaned, no real caller anywhere**: `plot_mpsths_old.m`
    (a stale predecessor of `plot_mpsths.m`, same function name, superseded),
    `plot_mpsth_xsubject.m` (zero real callers found, only self-referential
    doc mentions), `plot_session_timecourse.m` (its one caller,
    `pop_DAPhotometry.m`, lives in a `deprecated\` folder, and it operates
    on `aPD` arrays via `evalin`, a different data model than the rest of
    this family anyway).
  - **Real callers, but gated on `plot_timecourse`'s `use_this_psth`
    raster-reuse path** (already out of scope from the `plot_timecourse.py`
    round, and a much bigger undertaking than anything else in this
    category): `plot_mpsth_xneuron`'s `plot_type='both'` branch (1 real
    caller, `pop_DA_Uncertainty.m:154`), `plot_mpsth_xneuron_trials.m`'s
    `'both'` case (its one real caller, `pop_DA_Uncertainty_v2.m`, actually
    uses the default `plot_type='psth'`, not `'both'`).
    ~~`plot_mtimecourses.m`, `plot_neuron_psths.m`~~ -- **correction**:
    these two are **now ported** (see `plot_timecourse.py`'s module-map
    entry above) -- their one real caller
    (`demo_analyse_state_space.m`'s final cell, via `libtimeseries/probe_recording_sample.mat`)
    turned out not to pass `use_this_psth` at all, so this specific
    deferral reason didn't actually apply to them; the earlier note
    conflated "bottoms out in the same raster machinery as the
    `use_this_psth`-gated functions above" with "requires that specific
    unported path," which wasn't true for either function's real usage.
  - **`plot_mpsths_table.m`/`filter_psth.m` are now ported** (real caller:
    `pop_DA_GCaMP_ramping.m`, via `protocol_specific/DARamping/
    pop_DA_GCaMP_ramping.py`) -- only `filter_psth.m` itself was needed,
    not its siblings `filter_psth_by_n.m`/`filter_psth_by_cond.m`/
    `filter_psth_group.m` (111 lines; the 33/29/192-line siblings remain
    unported -- `plot_mpsths_table`'s real calls here never set
    `filter_grp`, the only param that would reach `filter_psth_group.m`).
    `is_sk_member`/`is_uk_member` (`libpopulation/grouping.py`, ported the
    same round) are `filter_psth.m`'s own real dependencies.
  - `plot_mpsth_xgrp.m` (real callers: `pop_DA_GCaMP_ramping.m` -- but not
    reached by the ported subset, lines 1-433 -- `pop_JAWS_test.m`) needs
    `grp_psth_structs.m`, which itself needs `unitkey2str.m` (already
    flagged elsewhere as a trivial future addition) and `munique` (not
    yet investigated) -- still deferred, strongest remaining candidate in
    this bucket. `plot_mxmygrp.m` is covered separately below (a
    different bucket -- it has no live reachable call path at all, not
    just a longer dependency chain).
  - `homogenize_psths`'s `use_subgrp_psths=1` branch -- confirmed via the
    same real-caller search: **zero** call sites anywhere in `libkm` or
    `km_internal` set it to 1 (only appears in parameter-default
    definitions) -- dead code in practice, not just unexercised by the
    demo. `nullify_psth.m` (its only real dependency, since it doesn't
    call `modify_psth.m` at all) is trivial (~15 lines) but not worth
    porting for a branch nobody exercises.
  - `adjust_psth_range`'s `adjust_x_anyway` path **is now ported** (real
    usage: `Z:\km_lab\km_internal\protocol_specific\DARamping\
    DARMP_SPD_PLOT_SESSION.m`/`DARMP_CLOOP_SPD_PLOT_SESSION.m`, and the
    demo via `plot_mpsths_foreach`) -- implemented directly in
    `adjust_psth_range` (only `modify_psth.m`'s `'adjust_x'` op is needed,
    and `Psth`'s fields are static dataclass fields, not a dynamic MATLAB
    struct, so `modify_psth.m`'s struct/cell/double dispatch doesn't
    apply) rather than porting a separate `modify_psth` module. Found a
    real bug in the process -- see "Known deviations" below.
  - `print_psths_loading_info.m` -- purely a console `disp()` convenience
    that prints a reloadable MATLAB command string; no functional effect.
  - ~~Byte-exact replication of MATLAB's `ginfo` hash-encoding scheme~~ --
    **correction**: `homogenize_psths` previously grouped by `(n_grp,
    unq_grp_label tuple)` via `collections.Counter` instead of MATLAB's
    exact ASCII-sum hash, on the assumption that this was "same behavior,
    different mechanism." That assumption was **wrong** -- found via a
    real, visible bug in `pop_DASensor_ramping.py`'s `VR_REW_SIZE2` tag:
    9 sessions split into a genuine 4-vs-4 tie between two label patterns
    (`Rew=8/46` vs `Rew=25/150`), and `Counter.most_common()`'s
    insertion-order tie-break picked the *other* 4-session group than
    MATLAB's `mode()` did, averaging over a materially different subject
    set (peak DA off by 3-4x for two of the four groups, not a cosmetic
    difference). `homogenize_psths` now implements MATLAB's exact
    algorithm (confirmed via the MATLAB MCP tool by reading
    `homogenize_psths.m` directly): `grp_hash = sum(ord(c) for c in
    ''.join(unq_grp_label)) * 10000 + n_grp` per psth, then the *modal*
    `grp_hash` (ties broken toward the smallest hash, MATLAB's own
    documented `mode()` tie-break rule -- see `_mode_smallest_tie`) is
    the accepted pattern; a psth is kept only on an exact hash match, not
    just a matching `n_grp`. All 174 existing tests still passed
    unchanged after the fix, and the specific tie case was verified
    against a live MATLAB workspace (`_mode_smallest_tie` correctly picks
    the 55,600,004 hash over 57,420,004, matching MATLAB's real choice).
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
  - **Parts 3-4 of the demo are now ported (2026-12-16)** -- see the `demo/`
    section below; only the fig2pdf/figtag2fig/formatfig figure-export cells
    are skipped. The `asave_psth`/reload/`plot_barpair`/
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
  `SaveResults.m` -> `save_results`, `StoreResults.m` -> `store_results`,
  all in `libbigtable/population_data.py`) is **now partially ported**,
  validated against real data (`Z:\km_lab\libkm\demo\<mid>\{exp_params,beh}.dat`,
  10 mice, the exact config `demo_population_analysis_framework.m` itself
  uses -- see `tests/libbigtable/test_bigtable.py`). Scoped to what that real data and
  demo exercise; a lot of the ~36-file `libbigtable` category is legacy or
  dead code, but not all of it -- a follow-up real-caller search across
  `Z:\km_lab\km_internal\` (not just `libkm` itself) corrected several
  items below that an earlier pass had wrongly called dead code purely
  because they had no callers *inside* `libkm`:
  - `LoadPopulationDataKey.m` (distinct from `LoadPopulationData.m`/the
    `_old` variants/`LoadPopulationData_dataset.m`, which really are
    dead) -- **has real active (non-deprecated) callers**
    (`km_internal\analysis_general\common\DAOptoStim.m`,
    `pop_DAWhisking.m`) using the legacy 4-column key
    (`MonkID/CellID/ElectID/UnitID`) instead of `str2unitkey5`'s 5-part
    key. Still deferred -- no real fixture data validates this specific
    variant, and porting it would substantially duplicate
    `load_population_data`'s logic under a different key scheme -- but
    not because it's unused.
  - `ExtractUnitInfo.m`'s TT/FP/BlackRock electrode-naming quirk handling --
    primate-era; real current `.dat` files already match `str2unitkey5`'s
    format directly, so `load_population_data` reuses that instead of
    porting this parsing logic a second time.
  - `ReadCellDataByHeaders.m` -- only called by the legacy loaders above.
  - `LoadTuningCurves5Key.m` **is now ported** as `load_tuning_curves_5key`
    (`libbigtable/tuning_curves.py`), validated against its one confirmed
    real active caller's exact config
    (`Z:\km_lab\km_internal\protocol_specific\DARamping\pop_DA_GCaMP_ramping.m`:
    `TCExt='.mat'`, `TCSummary='trial_data\'`, `TCMatInfo` in
    `{'one_time_params','params','tr','trial_data'}`) against real
    per-unit fixture data (`Z:\UchidaLab_repos\HyungGoo\Analysis\27\
    trial_data\`, outside `Z:\km_lab` -- the first bigtable fixture from a
    personal repo rather than the shared demo data). Only the
    single-`.mat`-variable-per-result mode is ported -- the text-file
    branch (`TCMatInfo{i}` empty) and the multi-variable cell-array form
    of `TCMatInfo{i}` are unexercised by the real caller, so not
    representable at all (`TuningCurveSpec.mat_info` is a required
    field). Generating the fixture surfaced a real bug in the MATLAB
    source -- see "Known deviations" below.
    `LoadTuningCurvesKey.m`/`LoadTuningCurves.m` (the non-5Key siblings)
    remain deferred: diffed against `5Key`, they're functionally
    identical except for parsing unit keys via the legacy
    `ExtractUnitInfo.m` (TT/FP/BlackRock quirk handling, 4-column key, no
    `rid`) instead of `str2unitkey5` -- their real callers (`DAOptoStim.m`,
    `pop_DAWhisking.m`) use that legacy path, same reasoning as
    `LoadPopulationDataKey.m`'s deferral above. `DistributeNeuronMap`/
    `DistributeNeuronMap5Key`/`MatchNeuron5Key` (the real caller's next
    two lines after `LoadTuningCurves5Key;`, merging `cTC`/`TCunitkey`
    into `aPD`) are a distinct post-processing step, out of scope for the
    loader itself -- same precedent as `transfer_beh_to_neurons.m` being
    out of scope for `load_population_data`. Worth noting:
    `DistributeNeuronMap5Key.m`'s own header literally says
    `warning('DistributeNeuronMap 5key version is not tested.')`, and the
    real caller actually invokes the bare `DistributeNeuronMap;` (no
    "5Key" suffix) instead -- so even a from-source port would need to
    exclude the untested 5Key sibling regardless.
  - `StoreResults.m` **is now ported** as `store_results` (`ONE_FILE`
    mode only). Correcting an earlier claim: it does have real active
    callers, just not within `libkm` itself -- `Z:\km_lab\km_internal\
    analysis_general\save_behavior_data.m`/`save_neuron_data.m` write the
    exact `exp_params.dat`/`beh*.dat`/`fr*.dat` files
    `load_population_data`/`read_cell_data_key` already read, via
    `StoreResults`. A grep across all of `Z:\km_lab\km_internal\` found
    **zero** `gSave.type = ` assignments anywhere, so every real call
    site exercises the `ONE_FILE` default -- `KEY_FILES`/`PER_HOST`
    raise `NotImplementedError` since nothing real exercises them.
  - `WriteData.m` -- has real callers elsewhere in the lab (8 total,
    confirmed) but none touch the aPD/demo pipeline validated this round
    -- deferred.
  - `AppendColsToFile.m`, `addcol2datfile.m`, `LoadPopulationData_dataset.m`
    -- confirmed dead code (no external callers found anywhere in
    `Z:\km_lab`). `add_pcd_col.m`/`save_table.m`/`TC2array.m`, previously
    also called dead here, are **not** -- all three have real active
    callers in `km_internal` (e.g. `add_pcd_col` in
    `pop_DA_GCaMP_ramping.m`, `save_table` in several DARamping/
    `analysis_general` scripts, `TC2array` in `DAOptoStim.m`); the actual
    reason each stays out of scope: `add_pcd_col` is ambient-workspace
    (`evalin`/`assignin` on the caller's `aPD`), same permanent-language-gap
    bucket as the scalar-column-index convenience already excluded
    elsewhere in this port; `save_table` depends on both a MATLAB `table`
    argument and an ambient `global data` struct; `TC2array` operates on
    `TC`, the cell-array structure only the still-deferred
    `LoadTuningCurves*` family produces.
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
  - `save_key.m`/`load_key.m` -- generic key-based `.mat` persistence.
    `load_key` has zero real callers found anywhere. `save_key`'s only
    real (uncommented) caller anywhere in `Z:\km_lab` is
    `libtimeseries/save_psth.m` (already out of this round's scope, a
    `libtimeseries` concern) -- not any `libbigtable`/lab-analysis
    script; the one `km_internal` caller (`VarRew_plot_behavior.m`) has
    all 4 call sites commented out. Deferred.
  - `ReadDataFileHeader.m`, `generate_header.m` -- small internal helpers
    only used by out-of-scope callers or unrelated modules -- deferred.
  - `load_tabular_dataset_info.m`/`get_datanames.m`/`get_datanames_col.m`
    **are now ported** (`libbigtable/tabular_dataset.py`), validated
    against two real, messy lab spreadsheet exports (comment rows/columns,
    `%`-excluded animal columns, inline comments, embedded soft
    line-breaks) via the MATLAB MCP tool:
    `Z:\UchidaLab_repos\HyungGoo\BatchFiles\training_record_batch -
    DARamping_20200429.tsv` (row-oriented, `get_datanames`'s real caller
    `pop_DA_GCaMP_ramping.m`'s shape) and
    `Z:\UchidaLab_repos\Athar\BatchFiles\tD20200530.tsv` (columnar,
    `get_datanames_col`'s real caller `pop_DARampingSU.m`'s shape).
    `trim2table.m` isn't ported as a separate function -- it only exists
    to reconcile MATLAB `textscan`'s per-column ragged cell-array output
    into a rectangle, an artifact of `textscan`'s specific return shape; a
    Python row-by-row parser produces rectangular rows directly, so its
    logic (pad short rows to the header's column count) is folded
    directly into `load_tabular_dataset_info`. This work still unblocks
    the deferred "Parts 3-4 of `demo_timecourse_data_analysis.m`" round
    (not done this round) the same as previously noted.
  - The "directory of per-unit files" branch of `LoadPopulationData5Key.m`
    (lines ~242-330 of that file specifically, not `LoadPopulationData.m`;
    triggered when `ResultsSummary{iR}` is a directory path: globs
    `*.ext` and calls `ExtractUnitInfo` per matching file) -- a real,
    legitimate branch. Real per-unit test data exists (same
    `Z:\UchidaLab_repos\HyungGoo\Analysis\27\trial_data\` directory as
    `LoadTuningCurves5Key`'s fixture above) but lives outside `Z:\km_lab`,
    and porting it faithfully means also porting `ExtractUnitInfo.m`'s
    legacy TT/FP/BlackRock filename-parsing regex chain a second time
    (the two already-ported branches avoid this by reusing
    `str2unitkey5` instead) -- still deferred. `load_population_data`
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
  - **Update 2026-12-16**: `test_same_dist`'s and `plot_barpair`'s
    `test_type='par'` are now ported (needed by demo_timecourse_data_analysis.m
    Part 4): `anova1` + `multcompare`'s default Tukey-Kramer intervals
    (`scipy.stats.tukey_hsd`), and `anova_rm` + paired t-tests -- exact match
    to MATLAB (`tests/libpopulation/test_demo_part34.py`). `'par_cond'` errors
    in MATLAB too. `plotsqscatter`'s `'par'` still raises. Original note:
  - `test_same_dist.m`'s parametric branch (`anova1`/`multcompare`/
    `vartestn`/`kstest`/`ttest`) and every function's `test_type='par'`/
    `'par_cond'` option -- MATLAB-Statistics-Toolbox internals with no
    clean scipy equivalent (`multcompare`'s multiple-comparison
    correction especially), and not the default anywhere. Raises
    `NotImplementedError` with a clear message instead of silently doing
    something different. Correcting an earlier claim here: a real-caller
    search across all of `Z:\km_lab\km_internal` found exactly one real
    caller that reaches this branch
    (`Z:\km_lab\km_internal\analysis_general\common\
    plot_teleport_bet_tracks_w_diff_rewards.m:36`,
    `plot_bargrp(...,'test_type','par')`) -- not literally zero, but still
    thin enough (1 site) that the Statistics-Toolbox-parity effort isn't
    worth it yet.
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
    `normalize_by_grp.m` -- real callers exist but none are dependencies
    of any in-scope function -- deferred. `is_sk_member.m`/`is_uk_member.m`
    **are now ported** (`libpopulation/grouping.py`) -- see the
    `libtimeseries/population.py` round above for why (real,
    pervasively-used `is_uk_member` callers found across `km_internal`).
  - `plot_multiple_xmyerr.m` -- zero callers anywhere, dead.
  - `plot_mxmygrp.m` -- a real MATLAB dependency of `plot_timecourseMD.m`/
    `plot_timecourse.m`, but not wired into the current Python port
    (`plot_timecourse.py` has no equivalent call) and not exercised by
    either `libpopulation` demo. Confirmed via direct reads of every call
    site (during the `population.py` round above): its one real caller
    inside `libkm` is gated behind the unported `stream_2D` raster mode,
    and its one `km_internal` caller (`plot_vr_behavior.m:204`) is
    commented out -- no live reachable call path today, so porting it
    alone (it's a small, simple function) wouldn't unlock any real
    workflow. Still flagged for a future round alongside `stream_2D`.
  - `gname2legend.m` -- confirmed to contain wrong/copy-pasted content
    (a duplicate of `plot_mxmygrp.m`'s code under the wrong function
    name), not a real implementation; verified directly it is **not**
    actually called by `plot_scatter.m` or anything else in scope here
    (which builds its own legend strings inline) -- no action needed.
  - `draw_errorbar.m`'s `'patch_tp'` mode (a transparent-vs-opaque
    cosmetic variant of `'patch'`) -- not exercised by either demo,
    deferred.

- **`libutil`** (`Z:\km_lab\libkm\libutil\`, ~150 files) has been fully
  surveyed via three parallel research passes, each cross-referencing real
  call-sites against every already-ported function. **Correction**: this
  survey originally concluded no new Python module was needed beyond
  `fullfact_vararg.py`, on the theory that `split_axes.m` was "purely
  cosmetic" like `mark_group_on_plot.m`'s linked-overlay-axes machinery --
  wrong for any call site where `split_axes`'s *positions* (not just its
  return value) are load-bearing, i.e. anywhere its output axes get
  individually plotted on with different content, which is most real call
  sites (see `libutil/split_axes.py` above). Confirmed harmless only in
  the one place this survey originally checked (`demo_timecourse_data_
  analysis.py`, where the return value genuinely goes unused). Otherwise,
  this directory remains overwhelmingly either confirmed dead code, MATLAB
  figure/axis-layout cosmetics matplotlib doesn't need (same bucket as
  `mark_group_on_plot.m`), a permanent language-level gap
  (`process_varargin.m`-style `evalin`/`assignin`/`inputname`
  metaprogramming -- `struct2var.m`, `var2struct.m`), or a MATLAB-`table`-
  consuming cluster (`filter_table*.m`, `flag_table*.m`, `group_table.m`,
  `table2uitable.m`, `ordercell_noerr.m`/`orderfields_noerr.m`/
  `ordertablecol_noerr.m`) that would force the declined `pandas`
  dependency -- confirmed to have **zero real callers in scope**, so that
  question never actually comes up. The small NaN-aware helpers that
  *are* real dependencies of already-ported code (`nonnans`, `nunique`,
  `nonnan_unique`, `nnum`, `nfields`, `nnan`, `nanzscore`, `nansem`,
  `minmax`) are all already correctly inlined as ordinary NumPy
  expressions throughout `libtimeseries`/`libpopulation` -- not extracted
  into a named module since nothing needs them as a reusable API; doing
  so now would be an unforced abstraction. `unitkey2str.m` (a clean
  inverse of the already-ported `str2unitkey5`) is real but has no live
  caller in the ported subset (`asave_psth.m`'s numeric-key path is
  bypassed by `psth_io.py:save_psth`'s string-only API) -- noted as a
  trivial future addition, not ported now. `str2unitkey3.m`/
  `str2unitkey4.m`/`hex2rgb.m`/`pick_alpha.m`/`get_analysis_fpath.m`/
  `dir_fp.m`/`table2ginfo.m` and most of the position/size/tick-cosmetics
  cluster (`shrinkfig`, `resizefig`, `rescale_axes`, `linkaxes*`,
  `position_legend`, `colorbar_small`, etc.) are confirmed dead code.
  `ginfo2grp.m`/`superimpose_axes.m`/`set_equal.m`/`set_two_ticks.m` are
  real but tied to already-excluded code paths (table-as-`grp`,
  `roc==2`/`pBaseDiff` overlays, `plot_mpsth_xneuron`'s unexercised
  `'attach'` axis mode). What this survey *did* surface -- worth doing,
  and done -- were three concrete MATLAB-fidelity bugs in already-ported
  plotting code, found by reading `draw_refs.m`/`atitle.m` directly rather
  than trusting the earlier inline approximations (each documented inline
  at its fix): `plot_psma` (`plot_timecourse.py`) was drawing an extra
  horizontal reference line real MATLAB never draws (`draw_refs.m`'s
  `y_ref=NaN` branch skips it -- the reference line is drawn by the
  `plot_timecourse.m` orchestrator, not `plot_psma.m` itself, and only the
  vline); `plot_raster_array` (`plot_timecourse.py`) was missing a
  `y=n_trial` boundary hline `draw_refs(0, 0, n_trial, ax)` does draw;
  `plot_histgrp` (`libpopulation/plotting.py`) was missing MATLAB's
  short-range (`yl(2)<=5`) integer-y-tick forcing that avoids fractional
  `.5` tick labels. See "Known deviations" below for the one genuine
  (not-fixed) deviation this survey also surfaced, in `_atitle`. A fourth
  bug in the same `plot_histgrp` fix surfaced only once these three fixes
  were pinned down with real MATLAB-run-and-compare tests (see "Testing /
  MATLAB parity" below) rather than visual inspection alone: matplotlib's
  default autoscale-on-`plot()` was inflating `ylim` beyond the tallest bar
  when the median-marker triangles were plotted just above it, which real
  MATLAB's own output does not do -- fixed by capturing `ax.get_ylim()`
  and calling `ax.set_ylim(yl)` right before those triangle plots to lock
  the range first.

- **`libss`** (`Z:\km_lab\libkm\libss\`, ~20 files, state-space analysis)
  is now fully ported (`statespace.py`/`plotting.py`) -- but unusually,
  ported *ahead of* a confirmed real caller rather than following this
  project's normal "port what a real script needs" discipline. Already
  ported (as direct dependencies of `plot_timecourseMD.m`, this project's
  very first pipeline): `tcn2ss`/`ss2TCN`, `analyze_state_space`,
  `plot3_TCN`. A real-caller search across all of `Z:\km_lab\km_internal`
  (every `.m` file, `-i` case-insensitive, plus the internal-typo spelling
  `analzye_state_space`) for every remaining `libss` file came up **empty**
  -- each is referenced only by `libss`'s own `demo_analyse_state_space.m`/
  `demo_state_space_script.m`/`test_append_TN.m`, or (for
  `analyze_state_space_orig.m`) not referenced anywhere at all beyond being
  the confirmed literal predecessor of `analyze_state_space.m` (both files
  define an internal function named `analzye_state_space`, matching real
  MATLAB's own typo). The user asked to port the rest of `libss` anyway
  and validate once a real call site is found, rather than waiting --
  `tnc2ss`, `tcn2tcn`, `tntr2tnc`, `psth2ss`, `analyze_state_space_trials`,
  `analyze_state_space_orig`, `analyze_state_space_tnc`, `TrialBuffer`/
  `append_tn`, `WelfordAccumulator`/`inc_update_tnc` were ported (see
  `statespace.py`'s module-map entry above) ahead of validation.

  **Correction**: `demo_analyse_state_space.m` -- initially dismissed as
  "just the module's own demo, not a real caller" -- turned out to be a
  genuine, hands-on script against real experiment data on a *different*
  drive (`Y:\NeuRLab\Analysis\`, not `Z:\km_lab`/`Z:\UchidaLab_repos`,
  which is why the earlier `Z:`-scoped searches above never found it):
  `MotionParallaxFix_t<0,2>_psth_phase<0,180>_w80.mat` files (2 subjects,
  `100001`/`100002`), matching the 4 `mptype*_phase*.mat` fixture files
  already sitting in `libss/` (almost certainly cached snapshots of this
  exact workflow). Running it via the MATLAB MCP tool (read-only, no
  `.m` files touched) and comparing against the same real files loaded
  through Python (`load_psth_fpaths` directly on the 2 raw files, since
  `load_psth_files.m`'s own path resolution is lab-network infra, plus
  the demo's own inline `n_grp>=10` + `ginfo.unq_grp` filter -- not a
  full port of `filter_psth_by_n.m`) validated `psth2ss` and
  `analyze_state_space_orig` exactly on the first try. It caught a real
  bug in `analyze_state_space_tnc`, though: that function originally
  delegated entirely to `analyze_state_space` after a TNC->TCN permute,
  on the assumption that `analyze_state_space_TNC.m` computes
  pairwise-distance/RDM/PCA identically to the current `analyze_state_space.m`,
  just on differently-ordered input. `pca_explained` matched exactly
  (PCA *is* computed from z-scored data in both), which is what let the
  assumption slip through an initial PCA-only sanity check -- but `rdm`
  did not match at all. Reading `analyze_state_space_TNC.m` line-by-line
  confirmed why: it computes `pairwise_dist`/`rdm` from the **raw,
  un-normalized** `rspTNC` parameter directly (`tmp = rspTNC(:, :, iC)`,
  `squeeze(rspTNC(iTime, :, :))'`), never touching the z-scored `ss_rsp`
  -- unlike `analyze_state_space.m`, which reassigns `rsp_tcn` to its own
  z-scored version right after normalizing and computes both of those
  fields from *that*. Fixed by making `analyze_state_space_tnc` a real,
  standalone port of `_TNC`'s actual body (own `StateSpaceTNCResult`
  dataclass, since `_TNC`'s `res` struct doesn't have
  `eucl_dist`/`mahal_dist`/`eucl_dist_trial` at all -- reusing
  `StateSpaceResult` would have silently fabricated values for fields
  that don't exist in real MATLAB) rather than delegating. All of
  `psth2ss`/`analyze_state_space_orig`/`analyze_state_space_tnc` are now
  covered by `tests/libss/test_statespace_libss.py` (gated behind a
  `Y:\NeuRLab\Analysis\` availability skip, same pattern as
  `test_bigtable.py`'s `requires_demo_data`) -- shapes, corner values,
  and sums/means all matched exactly against the live MATLAB run.
  **Still unvalidated**: `tnc2ss`/`tcn2tcn`/`tntr2tnc` (not exercised by
  this demo's own workflow), `analyze_state_space_trials` (needs
  per-trial, not per-condition-averaged, input -- this demo only ever
  passes already-averaged psths), and `TrialBuffer`/`WelfordAccumulator`
  (`append_TN.m`/`inc_update_TNC.m` have no caller anywhere, including
  this demo -- only `test_append_TN.m`, a test file, exercises them).

  **`demo_analyse_state_space.m` is now ported in full** (`demo/demo_analyse_state_space.py`
  -- see its own "demo/" section entry below for the complete breakdown),
  including its final cell: real single-session multi-unit spike data
  (`libtimeseries/probe_recording_sample.mat`, 10 units, 207 trials)
  through `plot_neuron_psths`/`cluster_psths`/`psth2ss`. This surfaced a
  real finding: `plot_mtimecourses.m`/`plot_neuron_psths.m` (previously
  misclassified as "gated on `use_this_psth`," see the correction in the
  Part-2-population-plotting Scope bullet above) don't actually need that
  path for their one real call, so they're ported now too
  (`plot_timecourse.py`). Real MATLAB's own `plot_neuron_psths` call for
  this exact real data **used to crash** (a genuine, pre-existing
  `nanstd`/`compute_avggrp.m` array-size-mismatch bug, confirmed via the
  MATLAB MCP tool, unrelated to this port) before ever reaching
  `cluster_psths`/`psth2ss` -- the user fixed the bug directly in the
  real MATLAB source, and a re-run afterward validated everything
  downstream exactly: `plot_neuron_psths`'s `avg_psths.rate_rsp` (shape
  `[10, 1201]`, corner values and sum all matching to full float
  precision), `cluster_psths`'s k-means grouping (real MATLAB's
  `cid_kmeans = [1 3 1 1 3 3 1 1 2 3]` groups units identically to this
  port's own run -- compared by grouping, not exact label number, since
  cluster-id numbering is inherently arbitrary/seed-dependent), and
  `psth2ss(pop_psths)` (the real script's own final line as literally
  written, `psth2ss(avg_psths)`, remains uncorrected/unconfirmed -- see
  below -- but the intended-call substitution's shapes match real
  MATLAB's `psth2ss(pop_psths)` exactly: `[1201, 10]`/`[1201, 1, 10]`).
  Locked in as `tests/libss/test_statespace_libss.py`'s
  `test_plot_neuron_psths_matches_matlab`/`test_cluster_psths_matches_matlab_clustering`/
  `test_psth2ss_pop_psths_matches_matlab` (gated behind a
  `requires_probe_recording_data` skip marker). `cluster_psths` itself
  is scoped to its one real call's exact settings (`dimred='pca'`,
  `cluster_methods='kmeans'` default, `test_diff=0`) -- see
  `statespace.py`'s module-map entry above for the full exclusion list
  (those excluded branches -- significance testing, hierarchical-tree/
  t-SNE, nnmf -- remain unvalidated, since the one real call never
  exercises them). `cluster_psths` now draws **two** figures, matching
  real MATLAB's own `setpanel(2,2,...)`/`p1.pack('h',{1/4 1/4 1/2})`
  split exactly (an earlier draft combined everything into one 2x4
  `matplotlib` grid and was missing 2 of real MATLAB's 6 panels --
  caught via direct user review of the validation artifact): figure 1
  ("Dim. reduction...") has the population heatmap/PC-coefficient-lines/
  reconstructed-data/variance-explained 2x2 grid; figure 2 ("k-means
  clustering...") has 3 unequal-width columns (1/4, 1/4, 1/2, via nested
  `GridSpec`s) -- 2D/3D PC-score projections, sorted-by-cluster raster +
  cluster-size bar, and a second sorted raster + per-cluster mean+SEM
  line plot. That last pair is real MATLAB's `plot_timecourse`-via-
  `use_this_psth` raster-reuse output -- reproduced here directly via
  `compute_avggrp`/`plot_psma` on the same sorted data (same *effect*,
  a per-cluster mean+SEM trace) rather than porting the `use_this_psth`
  reuse mechanism itself. `ClusterPsthsResult` now exposes both figures
  as `fig_dimred`/`fig_kmeans`. **Correction**: figure 1's panel
  *positions* were initially wrong too (caught the same way, via direct
  user review) -- real MATLAB's `p.gna` ("get next panel") fills a
  `setpanel(2,2,...)` grid **column-major** (top-to-bottom within a
  column, then the next column), same convention as MATLAB's own `(:)`
  flattening elsewhere in this project, not row-major. The real call
  order (heatmap, PC-lines, reconstructed, variance-explained) therefore
  lands as heatmap=top-left, PC-lines=**bottom**-left,
  reconstructed=**top**-right, variance=bottom-right -- confirmed against
  the real exported figure. Don't assume row-major for any future
  `setpanel`/`gna`-based panel layout without checking a real render
  first.
  `plot_TCN.m` (2D predecessor
  of `plot3_TCN.m`, real MATLAB's own doc comment says "Please use
  plot3_TCN instead") is ported as `plot_tcn` in `plotting.py`. Both
  `plot3_TCN.m`/`plot_TCN.m`'s trajectory-animation frame loops, their
  `VideoWriter`-covered-by-`.save(...)` MP4/GIF export, and `plot3_TCN.m`'s
  real Travel/Pause/Resume `uicontrol` buttons are now all ported too, as
  `animate_plot3_tcn`/`animate_plot_tcn` and `animate_plot3_tcn_interactive`/
  `animate_plot_tcn_interactive` (see `plotting.py`'s module-map entry
  above for the full breakdown, including the one genuinely unportable
  piece -- MATLAB's `uiwait`/`uiresume` reentrant-callback pause
  mechanism, reproduced via matplotlib's own timer/Button primitives
  instead since the underlying mechanism has no Python equivalent). The
  `deprecated/` subfolder
  (containing an older `plot3_TCN.m`, correctly superseded by the
  top-level one already ported) and 4 `.mat` demo-fixture files were not
  ported -- nothing to port.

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
- `LoadTuningCurves5Key.m`'s final `cTC = cTC(iSortRow,:)` can index past
  the end of `cTC`. Real MATLAB grows `TCunitkey` unconditionally (one row
  per newly-seen unit key) but only grows the `cTC` cell array via
  explicit index assignment, which only happens when a requested
  `TCMatInfo` variable is actually found in that unit's file -- so if the
  highest-processing-order-index row never gets a successful match (e.g.
  its file is a per-electrode `_TT#_##`-suffixed file containing only
  `neuron_data`), `cTC` ends up with fewer rows than `TCunitkey`.
  Reproduced against real data (MonkOfInterest=27, sessions 10-16,
  `Z:\UchidaLab_repos\HyungGoo\Analysis\27\trial_data\`): crashes with
  "Index in position 1 exceeds array bounds. Index must not exceed 19"
  (`TCunitkey` had 23 rows). `load_tuning_curves_5key` instead keeps
  `cell`/`unitkey` always the same length, leaving unmatched entries as
  `None` -- see its docstring.
- `adjust_psth_range.m`'s `adjust_anyway=true` path returns `psth.x` in
  **milliseconds**, not seconds, and the reindexing itself is broken as a
  result. `adjust_psth_range.m`'s own local `x` variable is overwritten
  to ms on line 9 (`x = round(1000*x)`, evidently meant only for
  internal floating-point-safe comparison) and that same ms-scaled value
  is passed straight through to `modify_psth.m`'s `'adjust_x'` op as its
  `p1` argument, which both assigns it directly to `ret_psth.x` *and*
  uses it in `ismember(p1, psth.x)` against the **original, still-seconds**
  `psth.x` -- an unintentional scale mismatch, not just a mislabeled
  output. Reproduced against real data
  (`Z:\km_lab\libkm\libtimeseries\GCaMP_TrialOn.mat`, target x extended
  well beyond the psth's own range): the real reindexed `mean` comes back
  almost **entirely NaN**, except for a tiny coincidental cluster of
  matches near `x=0` (where small ms-scale and seconds-scale numbers can
  numerically coincide) -- clearly not the intended "expand the psth,
  NaN-pad only the genuinely-missing edges" behavior the parameter's own
  MATLAB doc comment describes. `adjust_psth_range`'s `adjust_anyway=True`
  path instead implements that intended behavior: `psth.x` stays in
  seconds (the original `x` argument), and every time-series field is
  reindexed via an exact (unscaled) lookup into the original `psth.x`,
  NaN-padding only target positions the original genuinely doesn't have.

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
- **Correction to an earlier design decision**: `read_cell_data_key`
  previously parsed `nkey5` via `str2unitkey5` instead of porting
  `ExtractUnitInfo.m` a second time, on the reasoning that current real
  `.dat` files "already match `str2unitkey5`'s format directly." A real
  end-to-end run of `protocol_specific/DARamping/pop_DA_GCaMP_ramping.py`
  against real data proved that reasoning wrong: `Z:\UchidaLab_repos\
  HyungGoo\Analysis\110\ramping_fp_v3.dat` contains the genuinely
  malformed dataname `m110s3r1eu1` (missing the electrode-id digit
  between `e` and `u`), which `str2unitkey5` fails to parse at all
  (all-NaN), while real MATLAB's `ExtractUnitInfo` -- confirmed via the
  MATLAB MCP tool -- parses it leniently via a partial `sscanf` match,
  successfully recovering `mid=110` (just `eid=uid=-1`) since `sscanf`
  keeps whatever prefix matched instead of requiring the whole string to
  match. The `str2unitkey5`-based NaN caused a real, reproducible crash
  (`LoadPopulationData5Key.m`'s "incorrect subject number" check --
  `NaN != 110` -- which real MATLAB's `ExtractUnitInfo`-based `nkey5`
  never triggers for this file). `extract_unit_info` is now a real port
  of `ExtractUnitInfo.m`, and `read_cell_data_key` uses it instead of
  `str2unitkey5`; the full existing test suite (all fixtures generated
  from well-formed names, where both parsers agree) still passes
  unchanged, confirming the swap is safe for everything already shipped.
- `LoadTuningCurves5Key.m` is also a MATLAB script, `eval()`-injecting
  `TC<name>` column-index variables the same way `LoadPopulationData5Key.m`
  does -- `load_tuning_curves_5key` follows the same `TuningCurveSpec`-list
  + `TuningCurveData.col: dict[str, int]` treatment as `load_population_data`/
  `ResultSpec`/`PopulationData.col`. `TuningCurveData.cell` entries are
  left **opaque**: whatever `scipy.io.loadmat(..., struct_as_record=False)`
  returns for that `.mat` variable (a `mat_struct` for a MATLAB struct, an
  `ndarray` for a numeric array) is stored as-is, matching MATLAB's own
  `cTC{iRow,iR} = tmp.(TCMatInfo{iR})` (a plain assignment, never
  interpreting the struct's own fields) -- same precedent as `ginfo`/
  `Psth.event` being passed through best-effort elsewhere in this port.
- `load_tabular_dataset_info.m` declares 4 outputs (`[cD, tD, cTag, tTag]`)
  but only ever assigns the first two (`cD`, a cell array; `tD`, a MATLAB
  `table` built from `cD`) -- `cTag`/`tTag` are never assigned anywhere in
  the function body and would error "not assigned" if a caller requested
  them. Both real callers found request only 1-2 outputs, and in every
  case traced through actually end up using `cD` (the cell array), not
  `tD` -- confirmed empirically: `pop_DA_GCaMP_ramping.m`'s
  `tD = load_tabular_dataset_info(...)` (1 output) binds MATLAB's *first*
  declared output to that local variable regardless of its name, so
  despite being called `tD` it's actually `cD`
  (`class(tD) == 'cell'`, verified via the MATLAB MCP tool);
  `pop_DARampingSU.m`'s `[cD, tD] = load_tabular_dataset_info(...)` (2
  outputs) explicitly uses `cD` for every subsequent
  `get_datanames_col(cD, ...)` call. Since no real caller ever constructs
  or passes an actual `table` into `get_datanames`/`get_datanames_col`,
  those functions' `istable(tD)` branches are dead code in practice --
  `load_tabular_dataset_info` returns the cell-array grid directly
  (`list[list[str]]`, no `table`/`cTag`/`tTag`, no pandas dependency), and
  `get_datanames`/`get_datanames_col` skip the `istable` branch entirely.
- `get_datanames`/`get_datanames_col`'s list-of-tags combine branch (e.g.
  `get_datanames(grid, ['VR_DAY1', 'VR_DAY2'])`) only computes `dnames` in
  real MATLAB -- `mids`/`sids` stay at their initial empty values
  regardless of what the individual per-tag sub-calls found. Confirmed by
  reading the source (the branch `return`s immediately after the
  `dnames` concatenation, before the `mids`/`sids` computation later in
  the function ever runs). Not a bug, replicated exactly -- don't "fix"
  this to aggregate mids/sids across the list, that would be a real
  behavior change from MATLAB.
- MATLAB's `dnames(:)'` (used in both functions to flatten a matched
  submatrix into a row vector) is **column-major**, not row-major --
  easy to get backwards. Caught via exact byte-for-byte comparison
  against MATLAB's own printed dataname order for `get_datanames(cD,
  'all')`, not just count-matching -- a first implementation attempt
  produced the right *set* and *count* of datanames but the wrong order,
  which a count-only or set-only test would have missed entirely.

**`libpopulation`-specific deviations**:
- **`corr_n`'s Spearman p-value at small N (exact for N<=9, approximate
  for N>=10)**: real MATLAB's `corr(x,y,'type','Spearman')` computes an
  **exact** p-value (full permutation enumeration of the null
  distribution of `D2 = sum((i-pi(i))^2)`, via `rho = 1 - 6*D2/(n*(n^2-1))`)
  for small N with no ties -- `scipy.stats.spearmanr`'s p-value is always
  the asymptotic t-approximation, regardless of N, and the two
  meaningfully diverge below about N=20 (confirmed empirically via the
  MATLAB MCP tool across N=4..20: real differences up to ~0.03-0.04 at
  N=8-14, shrinking to <0.002 by N=15-19, and matching almost exactly by
  N=20). Found via a real, previously-undetected discrepancy in a
  `pop_DASensor_ramping.py` scatter legend (N=10, r=0.64: MATLAB
  p=0.054, this port's old p=0.048) -- `corr_n` itself had almost no
  direct numeric test coverage before this (`tests/libpopulation/test_population_plots.py`
  only checked N-counting, not p-values), and every existing fixture
  that indirectly exercises it (`plot_scatter`/`plotsqscatter` numeric
  tests) happened to use large-enough N that the gap was invisible.
  `libpopulation/stats.py`'s `corr_n` now computes the exact p-value via
  `_exact_spearman_p`/`_exact_spearman_d2_dist` (the latter
  `lru_cache`d, since the null distribution depends only on N -- the
  worst case, N=9, takes ~2s to enumerate 362880 permutations the first
  time, instant on every subsequent call) whenever `2<=N<=9` and neither
  input has ties. **Confirmed exact match at N=8 and N=9**; **NOT**
  extended to N>=10 -- brute-force enumeration is only tractable up to
  N~10-11 (10! took ~19s in this port's own verification, and even then
  didn't match MATLAB, confirming MATLAB switches away from true-exact
  at N=10), and real MATLAB's N>=10 method is almost certainly an
  Edgeworth-series approximation (the well-known "AS 89" algorithm,
  Best & Roberts 1975) whose exact coefficients weren't available to
  verify against here -- shipping a from-memory reimplementation without
  being able to check it would risk a confidently-wrong result, worse
  than the known, bounded, already-present asymptotic-approximation gap.
  If N>=10 parity is ever needed, implement AS 89 properly (from a real
  reference, not memory) rather than guessing.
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
  `plot_bargrp`'s "N=..., pD=..." title). One remaining known deviation
  from `atitle.m`'s exact behavior (confirmed by reading `atitle.m`
  directly during the `libutil` survey, not fixed): real MATLAB
  conditionally **merges** a new fragment onto the *same* line
  (`/`-joined) instead of starting a new stacked line, whenever the
  combined fragment length is under its `MAX_CHAR_LEN=20` --
  `_atitle` always stacks as a new line regardless of length. Not
  implemented -- the exact character-count-based branching adds real
  complexity for a rarely-hit case (most fragments used in this codebase
  already exceed 20 chars, e.g. `"N=100, r=0.91 (p=1.3e-39)"`).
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

`tests/libss/test_statespace_libss.py` validates `psth2ss`/`analyze_state_space_orig`/
`analyze_state_space_tnc` against a live MATLAB run of `libss/demo_analyse_state_space.m`'s
own real workflow (Motion Parallax fixation psths from `Y:\NeuRLab\Analysis\`,
2 subjects) via the MATLAB MCP tool -- not a synthetic fixture like the rest of
this section, since the point of this round was specifically to validate
against the one real caller found for these functions (see the `libss` Scope
entry above for the full story, including the real `analyze_state_space_tnc`
bug this caught). Gated behind a `requires_motion_parallax_data` skip marker
in case `Y:\` isn't reachable in some environment, same pattern as
`test_bigtable.py`'s `requires_demo_data`.

`tests/libtimeseries/test_vs_matlab.py` cross-checks the compute pipeline (alignment, rate,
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

`tests/libtimeseries/test_psth_io.py` (`psth_io.py`'s tests) lives in its own file rather
than `test_vs_matlab.py` since it mixes pure-Python round-trip tests with
one MATLAB-fixture-based batch (`ref_psth_saved_by_matlab.mat`, saved by
the real `asave_psth.m`) -- the module's docstring explains why the
*reverse* direction (a Python-saved file loading correctly in real MATLAB)
was verified manually via the MATLAB MCP tool instead of being automated:
there's no live MATLAB engine wired into the pytest run.

`tests/libbigtable/test_bigtable.py` (`libbigtable/population_data.py`'s tests) checks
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

`tests/libbigtable/test_bigtable_tuning_curves.py` (`libbigtable/tuning_curves.py`'s
tests, kept separate from `test_bigtable.py` matching the module split)
checks `load_tuning_curves_5key` against real per-unit `.mat` data
(`Z:\UchidaLab_repos\HyungGoo\Analysis\27\trial_data\`, mouse 27,
sessions 10-16, 23 real files) and a MATLAB-computed reference
(`ref_tuning_curves_5key.mat`) generated by running the real
`LoadTuningCurves5Key.m` via the MATLAB MCP tool with its one confirmed
real caller's exact config. This is the first `libbigtable` fixture
sourced from outside `Z:\km_lab` (a personal repo instead of the shared
demo data) -- gated behind a `requires_data` skip marker mirroring
`test_bigtable.py`'s `requires_demo_data`, in case that path isn't
reachable in some environment. Running the real function this way is
what surfaced the `cTC`-undergrowth bug documented in "Known deviations"
above -- worth remembering the general lesson from the `libbigtable`
round before it (`ref_bigtable_population.mat`'s `transfer_beh_to_neurons`
capture-timing bug): running the *actual* real MATLAB source function
against real data, not just reasoning about it from reading the code,
keeps finding real bugs that reading alone misses. Since `TCunitkey` is
reassigned to its sorted form *before* the crashing line, and MATLAB
scripts share the calling workspace, the fixture could still be captured
by letting the crash happen and reading `TCunitkey`/`cTC` back out of the
workspace afterward, rather than needing to avoid the crash entirely.

`tests/libbigtable/test_bigtable_tabular_dataset.py` (`libbigtable/tabular_dataset.py`'s
tests) checks `load_tabular_dataset_info`/`get_datanames`/`get_datanames_col`
against two real, messy lab spreadsheet exports (`ref_tabular_dataset_daramping.mat`:
row-oriented, `Z:\UchidaLab_repos\HyungGoo\BatchFiles\training_record_batch -
DARamping_20200429.tsv`, 34x33 after row/column elimination;
`ref_tabular_dataset_col.mat`: columnar,
`Z:\UchidaLab_repos\Athar\BatchFiles\tD20200530.tsv`, 132x10), each gated
behind its own `requires_*` skip marker. Both fixtures were generated by
calling the real MATLAB functions with exactly the output count each real
caller actually uses (1 output for `load_tabular_dataset_info`, confirming
via `class(tD)` that it's really the cell array `cD`, not a `table` --
see "Known deviations" above). Building this test caught a real, easy
column-major-vs-row-major flattening bug in the first implementation
attempt (see "Known deviations" above) -- caught specifically because the
test asserts on the *exact* dataname list (matched byte-for-byte against
MATLAB's own printed order), not just the count or set of datanames,
which a looser assertion would have let slip through.

`tests/libtimeseries/test_population.py` also covers the `adjust_x_anyway`/
`combine_psth_trials`/`is_sk_member`/`is_uk_member`/`cell2psths`/
`plot_multiple_psths`/`plot_mpsths_foreach`/`plot_combined_psth_raws`
round added to `population.py`. `combine_psth_trials` needed its own
synthetic fixture (`ref_population_combine_psth_trials_synth.mat`,
3 psths with genuinely different x ranges/group/trial counts) rather than
the real `GCaMP_TrialOn.mat` psths -- those turned out to have empty
`rate_rsp` (a saved population-summary file naturally drops raw per-trial
traces to save space), useless for testing the trial-stacking logic. The
fixture is loaded directly from the `.mat` file into `Psth` objects
(`_psth_from_matstruct`) rather than reconstructed via `np.arange`,
specifically to avoid floating-point `intersect`/`ismember` fragility --
confirmed empirically that MATLAB's own colon-operator-generated ranges
for two independently-specified x windows don't intersect cleanly at
every mathematically-expected point (tiny floating-point differences
between separately-constructed ranges), so reconstructing the same
ranges independently in Python risked a different (still both bit-valid)
intersection result. `adjust_x_anyway`'s NaN-padding case is verified
against hand-computed expected values instead of a MATLAB reference, for
the reason given in "Known deviations" above (the real MATLAB output for
that case is the very bug being fixed, not a valid target) -- a second
test (`test_adjust_psth_range_adjust_anyway_matlab_bug_confirmed`) does
load the real (buggy) MATLAB reference
(`ref_population_adjust_x_anyway.mat`) as a regression guard confirming
the bug's specific symptom (ms-scaled `x`) is what was actually observed,
not just theorized. `is_sk_member`/`is_uk_member` (tested in
`tests/libpopulation/test_population_plots.py`, since they now live in
`libpopulation/grouping.py`) use `ref_population_sk_uk_member.mat`.

`filter_psth`/`plot_mpsths_table` (also in `test_population.py`, added
for `protocol_specific/DARamping/pop_DA_GCaMP_ramping.py`) get
structural/smoke tests with synthetic data rather than a MATLAB numeric
fixture -- consistent with how this project treats plotting/orchestration
functions generally (their real numeric logic, `is_sk_member`/
`is_uk_member`, is already covered above); real-world validation instead
comes from the full `pop_DA_GCaMP_ramping.py` script run described below.
Building `is_sk_member` surfaced a real, generic Python gotcha worth
remembering for any similar list-comprehension-into-array helper:
`np.array([... for x in unitnames])` on an **empty** `unitnames` defaults
to `dtype=float64`, not `bool`, even when every individual element inside
a non-empty list would have been a Python `bool` -- silently breaks a
later `bool_array & bool_array` with a `TypeError` the moment a filter
call happens to have zero matches. Fixed by passing `dtype=bool`
explicitly rather than relying on inference.

`tests/libbigtable/test_bigtable.py` also covers `extract_unit_info` (real fixture,
`ref_extract_unit_info.mat` -- see "Known deviations" above for why this
function exists and what it fixed) and `transfer_beh_to_neurons`
(synthetic, hand-verified -- a straightforward row-copy operation with no
numerically interesting edge cases beyond the NaN-is-truthy-in-`any()`
quirk its own docstring already documents and its test exercises
directly). `tests/libbigtable/test_bigtable_tuning_curves.py` also covers
`match_neuron_5key` (synthetic, hand-verified -- deterministic
set-union/pad logic that direct computation already checks as rigorously
as a MATLAB fixture would, though also confirmed structurally sound
against real data via the `pop_DA_GCaMP_ramping.py` run below).
`tests/libutil/test_libutil_fullfact_vararg.py` checks `fullfact_vararg` against
real MATLAB output for both the 1-multi-element-arg and
2-multi-element-arg cases, asserting the exact row order (not just the
row set) since getting MATLAB's first-argument-varies-fastest convention
backwards would otherwise produce a same-set, wrong-order result a looser
assertion would miss.

**`protocol_specific/DARamping/pop_DA_GCaMP_ramping.py`** (the real
population-analysis script itself, not a `libkm` port -- see the Overview
section above) was validated by running it end-to-end against real data
and comparing against the real `.m` script's own output (via the MATLAB
MCP tool, `Z:\` untouched -- read-only `run(...)` calls only), checking
the `n=`/`filter_psth: filtered psths (n=...)` counts printed at each
data tag match. This is what surfaced two of the "Known deviations" above
(`extract_unit_info` vs `str2unitkey5`, `is_sk_member`'s empty-array
dtype) and one MATLAB-vs-Python language-semantic gap worth remembering
generally: MATLAB silently **auto-grows** an array when you assign past
its current end (e.g. `vr_start_sid(179) = x` when `vr_start_sid` only
has 147 elements -- fills the gap with zeros and extends); numpy raises
`IndexError` instead. `get_training_days.py` (this script's one helper)
originally pre-sized fixed arrays via `max(aPD(:,1))`, which is exactly
the case that breaks -- the real tabular dataset's registered subjects
(e.g. a GFP-control mouse id) can exceed the *filtered* `aPD`'s own max
subject id. Fixed by using plain dicts (`mid -> value`) instead of
fixed-size arrays, which need no upper bound at all.

`tests/libpopulation/test_population_plots.py` (`libpopulation`'s tests) checks Group A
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
`demo/demo_population_analysis_framework.py`'s `main_plotting_cells`, same split as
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

`tests/libutil/test_libutil_drawrefs.py` covers the three `draw_refs.m`/ytick
fidelity fixes found during the `libutil` scoping round (see the "Scope"
bullet above): `plot_raster_array`'s `x=0`/`y=n_trial` reference lines,
`plot_histgrp`'s short-range integer y-ticks, and `plot_timecourse`'s psma
axis drawing only the vline (not an extra hline) via the orchestrator's
own `draw_refs(0, 0, NaN, ax_psth)` call. Unlike the rest of
`plot_timecourse.py`'s plotting layer (no numeric return value to assert
against, validated only visually per the note above), these three are
specifically about *which reference lines/ticks get drawn* -- a property
directly inspectable via matplotlib's `Axes.lines`/`get_yticks()`, so this
file asserts on that directly rather than falling back to visual
comparison: an hline/vline is distinguished from a regular data line by
its blended transform (`ln.get_transform() == ax.get_yaxis_transform()`
for an hline, `ax.get_xaxis_transform()` for a vline), confirmed
empirically before relying on it. Fixtures (`ref_libutil_drawrefs.mat`)
are genuinely random (`rng`-seeded in MATLAB, not hand-picked or
real-session data) run through the real `plot_raster_array.m`/
`plot_histgrp.m`/`plot_timecourse.m` via the MATLAB MCP tool, with the
reference-line/tick ground truth captured via `findobj(ax,'tag','ref')`
and `get(gca,'ytick')` rather than eyeballed off a rendered PNG. Building
this test surfaced two real issues beyond the three fixes it set out to
check: the `plot_histgrp` ylim-autoscale mismatch noted in the "Scope"
bullet above (an actual MATLAB-fidelity bug, only caught because the test
asserted on `get_yticks()` numerically instead of a visual pass/fail), and
a test-isolation bug in this file itself -- `plot_histgrp`'s
`ax = ax or plt.gca()` MATLAB-style fallback was silently reusing a stale
figure left open by an earlier test in the same file, fixed by passing an
explicit freshly-created `ax` plus a module-level `autouse=True`
`plt.close("all")` fixture as a general safeguard.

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

All demo figures (`py_*.png` and the MATLAB references `matlab_*.png`) live in
`validation/demo/`. `validation/demo/index.html` links one MATLAB-vs-Python page per
demo (`demo_timecourse_data_analysis.html`, hand-made, also at
https://claude.ai/artifact/LQNs2eSVzVrGPhAwJsDqTE; the other three are generated from the
PNG names by `validation/demo/build_pages.py` -- re-run it after adding figures). The four
demo scripts are all in `demo/`, including `demo_analyse_state_space.py` (libss's library
code is in `libtimeseries/statespace.py`/`plotting.py`). Use static `<img>` tags in such
pages: images built in JavaScript do not show in claude.ai artifacts. The `matlab_ds_*.png`
files there are pop_DASensor_ramping references, not a demo.

`demo/demo_timecourse_data_analysis.py` ports the `plot_timecourse`-relevant
cells of `libtimeseries/demo_timecourse_data_analysis.m`'s Part 1
("single-session analysis") against real session data
(`Z:\km_lab\libkm\libtimeseries\sample_session.mat`; its `event` field is a
MATLAB `table` scipy can't read, so `demo/data/sample_session_event.mat`
holds a one-time flat-array export of its columns -- regenerate via MATLAB
MCP if `sample_session.mat` ever changes). Run it with
`.venv\Scripts\python.exe demo\demo_timecourse_data_analysis.py`; it writes
`validation/demo/py_*.png`. There's no committed MATLAB-side script (plotting
functions have no numeric output to assert against, per the note above) --
to regenerate the `matlab_*.png` reference images, re-run the same ~14
`plot_timecourse` calls via `mcp__matlab__evaluate_matlab_code` against
`Z:\km_lab\libkm`, saving each figure with `exportgraphics`. Cases 04
("Sorted by exp. condition (speed)") and 14 ("f(dist)") now pass
`test_diff=True`, matching real MATLAB's own `'test_diff', 1` on these
exact two calls (previously silently dropped since `compute_avggrp`
didn't support it yet -- see the `test_diff`/`pDiff`/`pBaseDiff` Scope
entry above) -- both now render real significance markers along the
bottom of the PSTH panel. Re-validated against a fresh live MATLAB
capture (`mcp__matlab__evaluate_matlab_code` against
`Z:\km_lab\libkm\libtimeseries`, same exact two real calls at
`demo_timecourse_data_analysis.m` lines 114/263-264, both with
`'test_diff', 1`) -- `matlab_04_stream_grp_sorted.png`/
`matlab_14_numeric_covariate.png` were regenerated from that capture and
now show the same gray-between-group/colored-vs-baseline marker pattern
as the Python side (case 14's markers are sparser than case 04's, as
expected given the coarser distance-binned x grid feeding the same
sparse-testing stride). The very first attempt at this reused an old
cached `matlab_04`/`matlab_14` pair that predated the `test_diff` port
entirely (captured without `'test_diff', 1` to match what Python could
do at the time) -- pairing it with the new Python markers would have
looked like a validated match but wasn't; caught by directly viewing
both images side by side before publishing, not by trusting the
filename/title alone.

`main_part2()` in the same script ports Part 2 (`plot_mpsths`/
`plot_mpsth_xneuron`) against the real `GCaMP_TrialOn.mat` (8 psths,
`n_grp=3`), writing `validation/demo/py_p0N_*.png`; its `event` field is loaded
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

The rest of the demo is ported too (2026-12-16): `main_quiz33` (offset psth
copies), `main_part3` (Part 3, against `Y:\NeuRLab\BatchFiles\example_dataset_table2
- sheet1.tsv` and `pop_neuron_LocOnV.mat`, whose `event` tables come from the
sidecar `demo/data/pop_neuron_locon_events.mat`), `main_quantify` (mpsths2rate +
the 3x3 population-analysis figure) and `main_part4` (plot_mtimecourses,
plot_neuron_psths incl. `n_per_plot=3`, cluster_psths, serialize_psths). Outputs
`py_q*/t*/u*/v*.png`; MATLAB references `matlab_q*/t*/u*/v*.png`. Only the
fig2pdf/figtag2fig/formatfig cells are skipped (figure export tooling).
Things this round found, all fixed: `plot_timecourse` split a plain-string
`event_header` into letters; `compute_avggrp`'s paired signrank crashed instead
of giving NaN when the groups have different non-NaN counts
(compute_avggrp.m:204-208); `save_results`/`store_results` wrote `.10g` instead of
MATLAB dlmwrite's `%.5g`, so stats on Python-written files differed slightly;
`plot_mtimecourses` lacked `large_scale` (column-major panels) and `n_per_plot`.
Also: `plot_bargrp`'s `yl_sigstar` (passed by the demo) doesn't exist in MATLAB
and is silently dropped there -- accepted as a no-op here. MATLAB gotcha when
running these: adding `genpath('Z:\km_lab\km_export\UchidaLab')` puts a second
`panel.m` first on the path and breaks `setpanel`; add only
`...\UchidaLab\NeuronClusteringTools` with `-end` (for `auROC`).

`demo/demo_population_analysis_framework.py` ports `libbigtable`'s own
`demo_population_analysis_framework.m` (`Z:\km_lab\libkm\demo\`, run
`python demo/demo_population_analysis_framework.py`): `main_load_population_data` (the
`load_population_data` load step against the real 10-mouse dataset there),
`main_plotting_cells` (that MATLAB demo's "task parameters and
behaviors"/"neural responses" `plot_bargrp`/`plot_scatter`/`plotsqscatter`/
`plot_barpair` cells, now that `libpopulation` is ported too -- numeric
parity for these exact calls is in `tests/libpopulation/test_population_plots.py`'s
`*_real_data_matches_matlab` tests), and `main_save_load_roundtrip` (a
`save_results`/`read_cell_data_key` round-trip). Writes
`validation/demo/py_bt_*.png`.

`demo/demo_population_functions.py` ports `libpopulation/demo_population_analysis_functions.m`
(synthetic data), covering the rest of the Group A/B functions not
exercised by `demo_population_analysis_framework.py`'s real-`aPD` cells (histograms, paired
bar plots, xy/line plots). Loads the exact same seeded (`rng(0)`) input
arrays `tests/libpopulation/test_population_plots.py` validates against, from
`tests/fixtures/ref_population_synthetic_input.mat`, so the Python and
MATLAB reference renders are guaranteed to use identical data. Writes
`validation/demo/py_pf_*.png`. To regenerate the `matlab_pf_*.png`/
`matlab_bt_p0*.png` references, re-run the same calls via
`mcp__matlab__evaluate_matlab_code` against `Z:\km_lab\libkm`, loading
`ref_population_synthetic_input.mat`/the real `aPD` (see this session's
history for the exact snippets), saving each figure with
`exportgraphics` -- `drawnow; pause(0.3);` first, same blank-frame gotcha
as the Part-2 population-plotting round above.

`demo/demo_analyse_state_space.py` ports `libss/demo_analyse_state_space.m` **in
full**, all 4 cells (see the `libss` Scope entry above for how this file
was confirmed to be a real caller, not just the module's own demo
scaffolding):
1. The real Motion Parallax workflow (real lines 1-59): the
   4-combination data-loading loop (`mp_types=[0,2]` x `phases=[0,180]`,
   real files under `Y:\NeuRLab\Analysis\{100001,100002}\`), `psth2ss` +
   `analyze_state_space`/`analyze_state_space_orig` on MP0 alone, the
   phase0+phase180-combined analysis, `analyze_state_space_tnc` on the
   combined TNC data, and the PCA-reprojection trajectory. Building this
   caught a real bug in an early draft: MATLAB's
   `TCN_MP = [TCN_MP0 TCN_MP180]` (a square-bracket horzcat on a 3D
   array) concatenates along dimension 2 -- the *condition* axis in
   MATLAB's `[Time,Cond,Neuron]` layout -- not neurons; the early draft
   concatenated along the neuron axis instead (`axis=2` in this port's
   own `[Time,Cond,Neuron]` convention), producing a phantom
   230-"neuron" PCA that only surfaced downstream, in the
   dimensionality-reduction cell, as a shape-mismatch crash against the
   real 115-neuron data. Requires read access to `Y:\NeuRLab\Analysis\`,
   same as `tests/libss/test_statespace_libss.py`.
2. A standalone synthetic sine/cosine dataset (real lines ~70-89,
   unrelated to Motion Parallax data), exercising `plot_timecourse_md`
   (already ported/validated elsewhere) on a synthetic 200-"neuron"
   `[Time, Neuron]` stream array -- `randn`-seeded (`rng(0)` here; the
   real MATLAB cell isn't seeded at all), so this is illustrative only,
   same as real MATLAB's own intent. The user later wrapped real
   MATLAB's `imagesc(ss_rsp)` call in `setfig(2,1); gna; ...; gna; ...`
   (evidently meant to combine the heatmap and trajectory into one
   figure) -- confirmed via the MATLAB MCP tool that this doesn't
   actually work (`plot_timecourseMD`'s own plotting creates new figures
   regardless of the caller's panel context, leaving the second panel
   empty); the underlying `ss_rsp`/`trig` formula is unchanged, so no
   Python code change was needed, just re-validation (see the artifact).
3. The real script's final cell: `probe_recording_sample.mat`
   (`Z:\km_lab\libkm\libtimeseries\`, 10 real units, 207 trials) through
   `plot_neuron_psths` -> `cluster_psths` -> `psth2ss`. Real MATLAB's own
   `plot_neuron_psths` call for this exact data **used to crash** before
   even reaching `cluster_psths`/`psth2ss` -- confirmed via the MATLAB
   MCP tool, a real `nanstd`/`compute_avggrp.m` array-size-mismatch bug,
   unrelated to this port -- so this cell was initially validated only
   structurally. The user then fixed the bug directly in the real MATLAB
   source; a re-run confirmed exact numeric parity throughout
   (`avg_psths.rate_rsp` shape/values/sum, `cluster_psths`'s k-means
   *grouping* matching real MATLAB's `cid_kmeans` exactly modulo
   arbitrary label numbering) -- see `tests/libss/test_statespace_libss.py`.
   Also corrects a second, separate real-script issue, still present in
   the fixed MATLAB source: MATLAB's own final line,
   `[ss_rsp rspTCN cF] = psth2ss(avg_psths)`, passes the single
   combined-population `Psth` struct (`fieldnames` = struct field names
   like `x`/`mean`, not per-neuron names) where `psth2ss` expects a
   per-neuron cPSTH dict -- this port uses `psth2ss(pop_psths)` (the
   per-neuron dict `plot_neuron_psths` also returns) instead, the
   evidently-intended call, confirmed to match real MATLAB's own
   `psth2ss(pop_psths)` shapes exactly when run directly. See
   `main_probe_recording`'s own docstring for the full reasoning on both
   points.

Run with `.venv\Scripts\python.exe demo\demo_analyse_state_space.py`; writes
`validation/demo/py_ss_*.png` (01-05: Motion Parallax; 06-07: synthetic;
08-09: probe recording). Each of the 3 cells above skips independently
with a clear message if its own required data isn't reachable. To
regenerate MATLAB-side references for cells 1 and 3, re-run the
equivalent calls via `mcp__matlab__evaluate_matlab_code` against
`Z:\km_lab\libkm\libss`/`Z:\km_lab\libkm\libtimeseries` (see this
session's history for the exact snippets) -- note real MATLAB's own
`analyze_state_space(TCN_MP0, ...)` call (single-MP0, no explicit
`traj_cmap`) throws a real, pre-existing `traj_cmap`-indexing bug inside
its own plotting code (documented in the validation artifact, not fixed
-- its return value is immediately overwritten by a later call in the
same real script anyway, so this never blocks the actual demo workflow).
