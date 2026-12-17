# pylibkm porting status

Porting status of the MATLAB toolbox `libkm` (`Z:\km_lab\libkm`) folders `libtimeseries`,
`libpopulation` and `libbigtable`. Only functions marked **Full (1:1)** can be relied on to
behave like the MATLAB original in every option. Detailed reasoning for each scope decision
and every intentional deviation from MATLAB is in `CLAUDE.md` ("Scope" and "Known deviations").

> [!WARNING]
> **Open items for HRK to review** (MATLAB behaviour that looks like a bug, kept as-is in
> Python for now so results match MATLAB):
> 1. **`realign_psth` puts the trigger at x = -2 bins, not 0** (-20 ms at 10 ms bins). Cause:
>    `array2array_fixwin.m` (`km_internal/analysis_general`) uses `off = nLen - tEvent`, which
>    places the trigger sample at column `nLen-1` of the `-nLen:nLen` output instead of the
>    centre. Python `libtimeseries/psth_ops.py:array2array_fixwin` copies this. Decide whether
>    to fix it in MATLAB and Python together.
> 2. **`modify_psth(..., 'cropright', ...)` errors in MATLAB** (assigns `iVT-1` values into
>    `iVT` slots). No caller uses it; Python raises `NotImplementedError`.
>
> 3. **`demo_population_analysis_framework.m` loads 0 psths** with its own
>    `ANALYSIS_ROOT = 'Z:/km_lab/libkm/demo/result'` (no trailing backslash), because
>    `load_psth_files` joins root and subject id without a separator. With a trailing `\` it
>    loads 299 lick psths. MATLAB side not changed.
> 4. **`test_psth(..., 'peak_time')` reports the peak one bin late.** It returns
>    `x(idx_win_start + p)` where `p` is the 1-based position of the max, so the time is the
>    bin *after* the peak (and it errors if the peak is the psth's last sample). Used by
>    `pop_DAWhisking.m`. Python (`libtimeseries/psth_stats.py:test_psth`) copies this.
> 5. **`normalize_by_grp.m` errors in current MATLAB** (`for iG = 1:gnumel`, but `gnumel` is the
>    per-group count vector: "Colon operands must be real scalars"). Older MATLAB would have
>    looped only `1:gnumel(1)`. Python normalizes every group (the evident intent). Caller:
>    `pop_DARampingSU.m`.

**Porting** column:
- **Full (1:1)** -- every option/branch of the MATLAB function is ported.
- **Partial** -- ported, but some options/branches are missing (listed in the notes column).
  Requesting a missing option raises `NotImplementedError` or is documented in `CLAUDE.md`.
- **Not ported** -- no Python equivalent yet; the notes name a real lab script that calls it.
- **Not ported (unused/legacy)** -- intentionally skipped: superseded, stub, or no real caller.
- **Demo script** -- MATLAB demo, not library code.

**Tested by** column: the test files (`tests/<lib>/`) and demo scripts that call the Python
function. Tests compare against real MATLAB output unless the test's docstring says the check
is synthetic; demos are compared visually against MATLAB figures. "none" means no test or demo
calls the function by name, although it may still run inside a tested caller (for example
`image_continuous_array` inside `plot_timecourse`).

Caller lists were found by a text search of `Z:\km_lab\libkm` and `Z:\km_lab\km_internal`.

## TODO (low priority, HRK 2026-12-14)

The remaining "Not ported" files are not important; left here for later.

- [ ] `test_clusters` (libtimeseries) -- needs unported `cluster_psths` options.
- [ ] `DistributeNeuronMap` (libpopulation) -- no-op on real data.
- [ ] `DistributeNeuronMap5Key` (libpopulation) -- marked untested in MATLAB itself.

## 1. Summary

| Folder | MATLAB files | Full (1:1) | Partial | Not ported | Not ported (unused/legacy) | Demo script |
|---|---|---|---|---|---|---|
| [libtimeseries](#2-libtimeseries-124-matlab-files) | 124 | 65 | 27 | 1 | 30 | 1 |
| [libpopulation](#3-libpopulation-59-matlab-files) | 59 | 19 | 6 | 2 | 30 | 2 |
| [libbigtable](#4-libbigtable-38-matlab-files) | 38 | 14 | 6 | 0 | 17 | 1 |
| [libff](#5-libff-4-matlab-files) | 4 | 3 | 0 | 0 | 0 | 1 |
| **Total** | **225** | **101** | **39** | **3** | **77** | **5** |

## 2. libtimeseries (124 MATLAB files)

| MATLAB function | Python function | Porting | Missing parts / notes | Tested by |
|---|---|---|---|---|
| `adjust_grp_markers` | -- | Not ported (unused/legacy) | no callers | -- |
| `adjust_psth_range` | `libtimeseries/population.py`: `adjust_psth_range` | Full (1:1) | population.py | `tests/libtimeseries/test_population.py` |
| `append_psth` | `psth_io.append_psth` (stub) | Not ported (unused/legacy) | **won't port (HRK 2026-12-14)**: legacy save format; stub raises NotImplementedError -- use psth_io.save_psth | tests/libbigtable/test_round10.py |
| `array2ts` | -- | Not ported (unused/legacy) | no callers | -- |
| `asave_psth` | `libtimeseries/psth_io.py`: `save_psth` | Full (1:1) | psth_io.save_psth | `demo/demo_timecourse_data_analysis.py`<br>`tests/libtimeseries/test_psth_io.py` |
| `cat_tpsths` | `libtimeseries/psth_ops.py`: `cat_tpsths` | Full (1:1) | psth_ops.py; checked on real demo lick/loc psths in both x_by modes; show_xlim GUI table not ported | `tests/libtimeseries/test_psth_ops_round3.py` |
| `cell2psths` | `libtimeseries/population.py`: `cell2psths` | Full (1:1) | population.py | `tests/libtimeseries/test_population.py` |
| `cluster_psths` | `libtimeseries/statespace.py`: `cluster_psths` | Partial | libss statespace.py; pca+kmeans only | `demo/demo_analyse_state_space.py`<br>`tests/libss/test_statespace_libss.py` |
| `color_legend` | `libtimeseries/plot_utils.py`: `color_legend` | Full (1:1) | takes a matplotlib Legend | `tests/libtimeseries/test_round6.py` |
| `combine_matfile` | `libtimeseries/psth_ops.py`: `combine_psths` | Full (1:1) | psth_ops.combine_psths; analysis_root is an argument (MATLAB uses global gC); fixes MATLAB's undefined fn{iD} in the duplicate-psth warning | `tests/libtimeseries/test_psth_ops_round2.py`<br>`tests/libtimeseries/test_psth_ops_round3.py` |
| `combine_psth_trials` | `libtimeseries/population.py`: `combine_psth_trials` | Partial | population.py; subset used by real callers | `tests/libtimeseries/test_population.py` |
| `combine_psths` | -- | Not ported (unused/legacy) | duplicate of combine_matfile, no callers | -- |
| `compute_avggrp` | `libtimeseries/avggrp.py`: `compute_avggrp` | Partial | avggrp.py; no test_timediff (anova_rm, ROC, FDR ported); a scalar x_base with no exact sample leaves pBaseDiff NaN, like MATLAB (round 11) | `tests/libtimeseries/test_avggrp_test_diff.py`<br>`tests/libtimeseries/test_testdiff_vs_matlab.py`<br>`tests/libtimeseries/test_psth_io.py`<br>`tests/libtimeseries/test_psth_ops.py`<br>`tests/libtimeseries/test_psth_ops_round2.py`<br>`tests/libtimeseries/test_psth_ops_round3.py`<br>`tests/libtimeseries/test_vs_matlab.py` |
| `compute_avggrpMD` | -- | Not ported (unused/legacy) | superseded by compute_avggrpTNC | -- |
| `compute_avggrpTCN` | -- | Not ported (unused/legacy) | superseded by compute_avggrpTNC | -- |
| `compute_avggrpTNC` | `libtimeseries/avggrp.py`: `compute_avggrp_tnc` | Partial | avggrp.compute_avggrp_tnc; no stats | `tests/libtimeseries/test_vs_matlab.py` |
| `compute_events_on_psth` | `libtimeseries/plot_timecourse.py`: `compute_events_on_psth` | Full (1:1) | plot_timecourse.py | `tests/libtimeseries/test_vs_matlab.py` |
| `compute_hist` | -- | Not ported (unused/legacy) | no callers | -- |
| `compute_psth` | `libtimeseries/rate.py`: `compute_psth` | Full (1:1) | rate.py | `tests/libtimeseries/test_vs_matlab.py` |
| `compute_rate` | `libtimeseries/rate.py`: `compute_rate` | Partial | rate.py; bPlotRawCh not ported (raises) | `tests/libtimeseries/test_plot_timecourse_options.py`<br>`tests/libtimeseries/test_psth_io.py`<br>`tests/libtimeseries/test_vs_matlab.py` |
| `compute_rateMD` | `libtimeseries/rate.py`: `compute_rate_md` | Partial | rate.compute_rate_md; stream only | `tests/libtimeseries/test_vs_matlab.py` |
| `concatenate_tpsth` | -- | Not ported (unused/legacy) | stub | -- |
| `conv2rate` | `libtimeseries/rate.py`: `conv2rate` | Full (1:1) | plot_timecourse.py | `demo/demo_timecourse_data_analysis.py`<br>`tests/libtimeseries/test_vs_matlab.py` |
| `demo_neural_data_analysis_data_prep` | -- | Demo script |  | -- |
| `demo_timecourse_data_analysis` | `demo/demo_timecourse_data_analysis.py` | Full | all cells except fig2pdf/figtag2fig/formatfig (figure export/publication formatting) | `tests/libpopulation/test_demo_part34.py` |
| `draw_errorbar` | `libpopulation/xy_plots.py`: `draw_errorbar` | Full (1:1) | all modes incl. 'patch_tp' | `tests/libtimeseries/test_round8.py` |
| `errorbar_line` | `libpopulation/xy_plots.py`: `draw_errorbar` | Partial | line mode of draw_errorbar; standalone use not covered | none (may run inside a tested caller) |
| `errorbar_patch_opaque` | `libpopulation/xy_plots.py`: `draw_errorbar` | Full (1:1) | patch mode of draw_errorbar | none (may run inside a tested caller) |
| `errorbar_patch_transparent` | `libpopulation/xy_plots.py`: `draw_errorbar(..., 'patch_tp')` | Full (1:1) | transparent SEM band | `tests/libtimeseries/test_round8.py` |
| `eval_psths` | `libtimeseries/psth_ops.py`: `eval_psths` | Partial | psth_ops.py; takes a Python callable instead of a MATLAB code string | `tests/libtimeseries/test_psth_ops_round3.py` |
| `filter_psth` | `libtimeseries/population.py`: `filter_psth` | Full (1:1) | population.py | `tests/libtimeseries/test_population.py` |
| `filter_psth_by_cond` | `libtimeseries/psth_ops.py`: `filter_psth_by_cond` | Full (1:1) | psth_ops.py; not compared with MATLAB (needs psths with ginfo) | none (may run inside a tested caller) |
| `filter_psth_by_n` | `libtimeseries/psth_ops.py`: `filter_psth_by_n` | Full (1:1) | psth_ops.py | `demo/demo_analyse_state_space.py`<br>`tests/libss/test_statespace_libss.py`<br>`tests/libtimeseries/test_psth_ops_round2.py` |
| `filter_psth_group` | `libtimeseries/psth_ops.py`: `filter_psth_group` | Full (1:1) | psth_ops.py; checked on 299 real demo psths | `tests/libtimeseries/test_psth_ops_round2.py` |
| `filter_psth_trials` | -- | Not ported (unused/legacy) | no callers | -- |
| `fit_psth` | `libtimeseries/fit_psth.py`: `fit_psth` | Partial | 'lsqlin_positive' and 'regress' match MATLAB; 'lasso' raises (MATLAB errors there too); `compute_gof` (km_internal libfit) ported alongside; the random sample of inputs shown differs | `tests/libtimeseries/test_round7.py` |
| `generate_axis` | `libtimeseries/plot_timecourse.py`: `plot_timecourse` | Full (1:1) | folded into plot_timecourse | `demo/demo_timecourse_data_analysis.py`<br>`tests/libpopulation/test_population_plots.py`<br>`tests/libutil/test_libutil_drawrefs.py` |
| `get_mpsths_events` | `libtimeseries/population.py`: `get_mpsths_events` | Full (1:1) | population.py | `tests/libtimeseries/test_population.py` |
| `get_plot_range` | `libtimeseries/plot_timecourse.py`: `get_plot_range` | Full (1:1) | plot_timecourse.py | `tests/libtimeseries/test_vs_matlab.py` |
| `grp_psth_structs` | `libtimeseries/population.py`: `grp_psth_structs` | Full (1:1) | checked on the 299 real demo lick psths for every group type; `munique` replaced by exact `np.unique`; `unitkey2str` ported alongside | `tests/libtimeseries/test_round5.py` |
| `homogenize_psths` | `libtimeseries/population.py`: `homogenize_psths` | Full (1:1) | population.py; list input, repack=0, use_subgrp_psths (round 13; numel/n_grp/idx_sorted_by_num expanded too, where MATLAB leaves them in subset form) | `tests/libtimeseries/test_population.py`<br>`tests/libtimeseries/test_round13.py` |
| `homogenize_psths_grp` | -- | Not ported (unused/legacy) | no callers | -- |
| `homogenize_psths_x` | `libtimeseries/psth_ops.py`: `homogenize_psths_x` | Full (1:1) | psth_ops.py; 'union' errors when the target x loses its endpoint to fp drift, same as MATLAB | `tests/libtimeseries/test_psth_ops_round2.py` |
| `image_continuous_array` | `libtimeseries/plot_timecourse.py`: `image_continuous_array` | Full (1:1) | plot_timecourse.py | none (may run inside a tested caller) |
| `load_all_psths` | `libtimeseries/psth_io.py`: `load_all_psths` | Partial | psth_io.py; no repo arg, no dataname_torun/bLoaded outputs | none (may run inside a tested caller) |
| `load_psth_files` | `libtimeseries/psth_io.py`: `load_psth_files` | Partial | analysis_root required (no global ANALYSIS_ROOT); root and mid joined with a separator; psth count matches MATLAB on demo data | `tests/libtimeseries/test_round8.py` |
| `load_psth_fpaths` | `libtimeseries/psth_io.py`: `load_psth_fpaths` | Full (1:1) | psth_io.py | `demo/demo_analyse_state_space.py`<br>`tests/libss/test_statespace_libss.py`<br>`tests/libtimeseries/test_psth_io.py` |
| `mark_group_on_plot` | `libtimeseries/plot_timecourse.py`: `mark_group_on_plot` | Partial | simplified overlay axes | none (may run inside a tested caller) |
| `modify_psth` | `libtimeseries/psth_ops.py`: `modify_psth` | Partial | psth_ops.py; all ops except cropright (broken in MATLAB: dimension mismatch, no callers) | `tests/libtimeseries/test_psth_ops.py` |
| `mpsths2rate` | `libtimeseries/psth2rate.py`: `mpsths2rate` | Full (1:1) | psth2rate.py | none (may run inside a tested caller) |
| `nullify_psth` | `libtimeseries/psth_ops.py`: `nullify_psth` | Full (1:1) | psth_ops.py | `tests/libtimeseries/test_psth_ops.py` |
| `plot_combined_psth_raws` | `libtimeseries/population.py`: `plot_combined_psth_raws` | Full (1:1) | population.py | `tests/libtimeseries/test_population.py` |
| `plot_continuous_array` | `libtimeseries/population.py`: `plot_continuous_array` | Full (1:1) | population.py | none (may run inside a tested caller) |
| `plot_event_on_psth_table` | `libtimeseries/plot_timecourse.py`: `plot_events_on_psth` | Full (1:1) | merged into plot_events_on_psth | none (may run inside a tested caller) |
| `plot_events` | `libtimeseries/plot_timecourse.py`: `plot_events` | Full (1:1) | axes kind comes from `ax.get_gid()` ('psth' or raster) instead of the MATLAB Tag; raster markers checked against MATLAB | `tests/libtimeseries/test_round6.py` |
| `plot_events_on_psth` | `libtimeseries/plot_timecourse.py`: `plot_events_on_psth` | Full (1:1) | plot_timecourse.py | none (may run inside a tested caller) |
| `plot_events_on_raster` | `libtimeseries/plot_timecourse.py`: `plot_events_on_raster` | Full (1:1) | plot_timecourse.py; round 6 fixed a row bug for NaN-group trials | `tests/libtimeseries/test_round6.py` |
| `plot_field_potential` | `libtimeseries/field_potential.py`: `plot_field_potential` | Full (1:1) | all numeric outputs match MATLAB (all/realign/sub_avg/best_unref); line colours approximate MATLAB's brighter/darker | `tests/libtimeseries/test_round6.py` |
| `plot_line_events_on_raster` | `libtimeseries/plot_timecourse.py`: `plot_events_on_raster` | Full (1:1) | plot_events_on_raster | none (may run inside a tested caller) |
| `plot_linesep` | `libtimeseries/plot_utils.py`: `plot_linesep` | Full (1:1) | | `tests/libtimeseries/test_round6.py` |
| `plot_mpsth_xgrp` | `libtimeseries/population.py`: `plot_mpsth_xgrp` | Partial | axis_type='new' only (parent_ax 'add'/'attach' overlay not ported, no real caller uses it); smoke-tested only (plotting) | `tests/libtimeseries/test_round5.py` |
| `plot_mpsth_xneuron` | `libtimeseries/population.py`: `plot_mpsth_xneuron` | Partial | population.py; plot_type 'psth' and 'both' (round 11; MATLAB's 'both' crashes); cmap, x_ref/y_ref, fig_title, smooth_win (no-op as in MATLAB) ported; parent_panel/parent_ax/axis_type raise | `tests/libtimeseries/test_plot_timecourse_options.py`<br>`demo/demo_timecourse_data_analysis.py` |
| `plot_mpsth_xneuron_trials` | `libtimeseries/population.py`: `plot_mpsth_xneuron_trials` | Partial | plot_type 'psth' and 'both' (+trial_lim; returns recomputed psths, MATLAB returns empties); smooth_win/cmap not passed | `tests/libtimeseries/test_round8.py` |
| `plot_mpsth_xsubject` | -- | Not ported (unused/legacy) | no callers | -- |
| `plot_mpsths` | `libtimeseries/population.py`: `plot_mpsths` | Full (1:1) | population.py; every MATLAB option ported (round 13: avg_grp, grp_order_only, sort_by_grp, pct_basediff, use_subgrp_psths, y_sigmark, legend_gnum, auto_filter_x, color_event_by_grp, check_event_timing; h_psth is a no-op in MATLAB too). check_event_timing=2 warns instead of a msgbox | `tests/libtimeseries/test_round13.py`<br>`tests/libtimeseries/test_testdiff_vs_matlab.py`<br>`demo/demo_timecourse_data_analysis.py` |
| `plot_mpsths_foreach` | `libtimeseries/population.py`: `plot_mpsths_foreach` | Full (1:1) | population.py | `tests/libtimeseries/test_population.py` |
| `plot_mpsths_old` | -- | Not ported (unused/legacy) | superseded | -- |
| `plot_mpsths_table` | `libtimeseries/population.py`: `plot_mpsths_table` | Full (1:1) | population.py | `tests/libtimeseries/test_population.py` |
| `plot_mtimecourses` | `libtimeseries/plot_timecourse.py`: `plot_mtimecourses` | Partial | plot_timecourse.py; large_scale + n_per_plot ported; no xdist | `tests/libtimeseries/test_plot_timecourse_options.py`<br>`demo/demo_timecourse_data_analysis.py` |
| `plot_multiple_psths` | `libtimeseries/population.py`: `plot_multiple_psths` | Full (1:1) | population.py | `tests/libtimeseries/test_population.py` |
| `plot_neuron_psths` | `libtimeseries/plot_timecourse.py`: `plot_neuron_psths` | Partial | plot_timecourse.py | `demo/demo_analyse_state_space.py`<br>`tests/libss/test_statespace_libss.py` |
| `plot_psma` | `libtimeseries/plot_timecourse.py`: `plot_psma` | Full (1:1) | plot_timecourse.py; round 13 added auto_filter_x, color_event_by_grp, ginfo legend labels in group order | `demo/demo_timecourse_data_analysis.py`<br>`tests/libtimeseries/test_avggrp_test_diff.py` |
| `plot_psma_backup` | -- | Not ported (unused/legacy) | backup copy | -- |
| `plot_psth` | -- | Not ported (unused/legacy) | no callers | -- |
| `plot_psth_xcorr` | `libtimeseries/population.py`: `plot_psth_xcorr` | Partial | correlation matrix (r, p) matches MATLAB `corr(...,'rows','pairwise')`; the average panel ignores `grp` (our plot_mpsths has no avg_grp) | `tests/libtimeseries/test_round7.py` |
| `plot_raster_array` | `libtimeseries/plot_timecourse.py`: `plot_raster_array` | Full (1:1) | plot_timecourse.py | `tests/libutil/test_libutil_drawrefs.py` |
| `plot_session_timecourse` | -- | Not ported (unused/legacy) | only deprecated caller | -- |
| `plot_timecourse` | `libtimeseries/plot_timecourse.py`: `plot_timecourse` | Partial | plot_timecourse.py; use_this_psth (rate_rsp form, round 11); no stream_2D/hist/lick/estimator etc. (unported options raise NotImplementedError) | `tests/libtimeseries/test_plot_timecourse_options.py`<br>`tests/libtimeseries/test_testdiff_vs_matlab.py`<br>`demo/demo_timecourse_data_analysis.py`<br>`tests/libpopulation/test_population_plots.py`<br>`tests/libutil/test_libutil_drawrefs.py` |
| `plot_timecourseMD` | `libtimeseries/timecourse.py`: `plot_timecourse_md` | Partial | timecourse.plot_timecourse_md; stream only | `demo/demo_analyse_state_space.py` |
| `plot_tuningfunc` | -- | Not ported (unused/legacy) | no callers | -- |
| `plotm_xsession` | `libtimeseries/plotm_xsession.py`: `plotm_xsession` | Full (1:1) | moved into libkm/libtimeseries from km_internal/analysis_general by HRK (2026-12-17). Deviations: pDiffRef holds signrank p-values in the median branch (MATLAB stores signrank's h there), and idx_ref is used for the test as well as the guard (MATLAB always tests against day 1) | `tests/libtimeseries/test_plotm_xsession.py` |
| `plotraster_array` | -- | Not ported (unused/legacy) | no callers (plot_raster_array.m is the live one) | -- |
| `print_psths_info` | `libtimeseries/psth_ops.py`: `print_psths_info` | Full (1:1) | psth_ops.py; returns a list of dicts instead of a MATLAB table | none (may run inside a tested caller) |
| `print_psths_loading_info` | -- | Not ported (unused/legacy) | console-only | -- |
| `psth2pd` | -- | Not ported (unused/legacy) | no callers | -- |
| `psth2pdcol` | -- | Not ported (unused/legacy) | no callers | -- |
| `psth2pdidx` | -- | Not ported (unused/legacy) | only used by dead psth2pdcol | -- |
| `psth2rate` | `libtimeseries/psth2rate.py`: `psth2rate` | Partial | psth2rate.py; numeric windows + 'peaktime'/'peak' (round 11); trial_rate output via `trial_data=True` (round 12); no dy/sum modes | `tests/libtimeseries/test_round11.py`<br>`tests/libpopulation/test_round12.py` |
| `psth2time` | `libtimeseries/psth2rate.py`: `psth2time` | Partial | psth2rate.py; no cell-array trigger | none (may run inside a tested caller) |
| `psth2tuningfunc` | `libtimeseries/psth2rate.py`: `psth2tuningfunc` | Full (1:1) | also returns the per-trial rates and remapped grp (MATLAB declares them but never sets them); `remap_array` ported to `libutil/remap_array.py` | `tests/libtimeseries/test_round5.py` |
| `psths2array` | `libtimeseries/psth2rate.py`: `psths2array` | Partial | debug imagesc panels not drawn; MATLAB's broken length-mismatch error message becomes a ValueError | `tests/libtimeseries/test_round5.py` |
| `psths2rate` | -- | Not ported (unused/legacy) | stub | -- |
| `psths2rocarray` | `libtimeseries/psth2rate.py`: `psths2rocarray` | Full (1:1) | matches MATLAB | `tests/libtimeseries/test_round8.py` |
| `psthstruct` | -- | Not ported (unused/legacy) | no callers | -- |
| `psthstruct2rate` | -- | Not ported (unused/legacy) | stub | -- |
| `quantify_psth_trials` | -- | Not ported (unused/legacy) | no callers | -- |
| `realign_psth` | `libtimeseries/psth_ops.py`: `realign_psth` | Full (1:1) | psth_ops.py (keeps MATLAB's -2-bin trigger offset from array2array_fixwin) | `tests/libtimeseries/test_psth_ops.py` |
| `refine_psth` | `libtimeseries/psth_ops.py`: `refine_psth` | Full (1:1) | psth_ops.py (refine_time is a no-op in MATLAB too) | `tests/libtimeseries/test_psth_ops.py` |
| `remove_empty` | `libtimeseries/population.py`: `remove_empty` | Full (1:1) | population.py | `tests/libtimeseries/test_population.py` |
| `resample_psths` | `libtimeseries/population.py`: `resample_psths` | Partial | raster + psth through plot_timecourse(use_this_psth) like MATLAB (round 12), `cmap` stands in for gP.cmap; numpy RNG (pop_DARampingSU ramping r: 0.458+/-0.030 vs MATLAB 0.460+/-0.034 over 20 seeds) | `tests/libtimeseries/test_round8.py`<br>`tests/libpopulation/test_round12.py` |
| `sample_trials_psth` | `libtimeseries/psth_ops.py`: `sample_trials_psth` | Full (1:1) | psth_ops.py (numpy RNG, so draws differ from MATLAB's randsample) | `tests/libtimeseries/test_psth_ops.py` |
| `save_psth` | -- | Not ported (unused/legacy) | superseded by asave_psth | -- |
| `select_representative_psths` | `libtimeseries/population.py`: `select_representative_psths` | Full (1:1) | population.py | none (may run inside a tested caller) |
| `serialize_psths` | `libtimeseries/psth_ops.py`: `serialize_psths` | Full (1:1) | psth_ops.py | none (may run inside a tested caller) |
| `serialize_single_psth` | `libtimeseries/psth_ops.py`: `serialize_single_psth` | Full (1:1) | psth_ops.py; events become a dict of <name>_G<g> | `tests/libtimeseries/test_psth_ops_round2.py` |
| `set_mpsth_titles` | `libtimeseries/population.py`: `set_mpsth_titles` | Full (1:1) | population.py | `tests/libtimeseries/test_population.py` |
| `sort_psth_structs` | `libtimeseries/population.py`: `sort_psth_structs` | Full (1:1) | population.py | `tests/libtimeseries/test_population.py` |
| `stream2cell` | `libtimeseries/rate.py`: `stream2cell` | Partial | rate.py; MATLAB's default func (@mat2cell, 1 arg) errors in current MATLAB, so the Python default returns the segment itself | `tests/libtimeseries/test_rate_round4.py` |
| `stream2rate` | `libtimeseries/rate.py`: `stream2rate` | Full (1:1) | plot_timecourse.py | `tests/libtimeseries/test_vs_matlab.py` |
| `stream2rateMD` | `libtimeseries/rate.py`: `stream2rate_md` | Full (1:1) | rate.stream2rate_md; func is called as func(seg, axis=0) (MATLAB calls func(seg,1), which breaks for @max) | `tests/libtimeseries/test_rate_round4.py` |
| `tb2tpsths` | `libtimeseries/psth_ops.py`: `tb2tpsths` | Full (1:1) | psth_ops.py; returns 2D lists + column names instead of MATLAB tables | `tests/libtimeseries/test_psth_ops_round3.py` |
| `tb2unitkey` | -- | Not ported (unused/legacy) | no callers | -- |
| `test_clusters` | -- | Not ported | caller pop_DARampingSU.m; needs cluster_psths options not ported (test_diff significance, nnmf, auto_crop_x) | -- |
| `test_mc_correct` | -- | Not ported (unused/legacy) | script, no callers | -- |
| `test_psth` | `libtimeseries/psth_stats.py`: `test_psth` | Full (1:1) | peak_time/roc/dprime; ROC value matches, permutation p uses numpy RNG; keeps MATLAB's one-bin-late peak time (open item 4); `rocN`/`ROC_signif_test` ported alongside | `tests/libtimeseries/test_round7.py` |
| `tpsth2psthst` | -- | Not ported (unused/legacy) | no callers | -- |
| `train2array_fixwin` | `libtimeseries/align.py`: `train2array_fixwin` | Full (1:1) | align.py | `tests/libtimeseries/test_vs_matlab.py` |
| `train2array_varwin` | `libtimeseries/align.py`: `train2array_varwin` | Full (1:1) | align.py | `tests/libtimeseries/test_vs_matlab.py` |
| `train2array_varwinMD` | `libtimeseries/align.py`: `train2array_varwinmd` | Full (1:1) | align.py | `tests/libtimeseries/test_vs_matlab.py` |
| `ts2array` | `libtimeseries/align.py`: `ts2array` | Full (1:1) | align.py | `tests/libtimeseries/test_vs_matlab.py` |
| `ts2count` | -- | Not ported (unused/legacy) | no callers | -- |
| `ts2feature` | `libtimeseries/rate.py`: `ts2feature` | Full (1:1) | rate.py; 'latency' and 'latency_nb' modes (all MATLAB has) | `tests/libtimeseries/test_rate_round4.py` |
| `ts2rate` | `libtimeseries/rate.py`: `ts2rate` | Full (1:1) | plot_timecourse.py | `tests/libtimeseries/test_vs_matlab.py` |
| `ts2trials` | `libtimeseries/rate.py`: `ts2trials` | Full (1:1) | rate.py | `tests/libtimeseries/test_rate_round4.py` |

## 3. libpopulation (59 MATLAB files)

| MATLAB function | Python function | Porting | Missing parts / notes | Tested by |
|---|---|---|---|---|
| `DistributeNeuronMap` | -- | Not ported | no-op for real configs | -- |
| `DistributeNeuronMap5Key` | -- | Not ported | untested in MATLAB itself | -- |
| `GenRegLineData` | `libpopulation/stats.py`: `gen_reg_line_data` | Full (1:1) | stats.py | none (may run inside a tested caller) |
| `GetResultFile` | -- | Not ported (unused/legacy) |  | -- |
| `MatchNeuron5Key` | `libbigtable/tuning_curves.py`: `match_neuron_5key` | Full (1:1) | libbigtable/tuning_curves.py | `tests/libbigtable/test_bigtable_tuning_curves.py` |
| `MatchNeuronKey` | `libbigtable/legacy_4key.py`: `match_neuron_key` (stub) | Not ported (unused/legacy) | **won't port (HRK 2026-12-14): 4-part-key loader; stub raises NotImplementedError** | `tests/libbigtable/test_round10.py` |
| `PopAnalysisDefs` | -- | Not ported (unused/legacy) |  | -- |
| `ReverseLine` | -- | Not ported (unused/legacy) |  | -- |
| `alternate_cols` | -- | Not ported (unused/legacy) |  | -- |
| `btwgrpfun` | -- | Not ported (unused/legacy) |  | -- |
| `check_table_values` | -- | Not ported (unused/legacy) |  | -- |
| `compare_cols` | -- | Not ported (unused/legacy) |  | -- |
| `corrN` | `libpopulation/stats.py`: `corr_n` | Partial | stats.corr_n; Spearman p approx for N>=10 | `tests/libpopulation/test_population_plots.py` |
| `datadiff` | -- | Not ported (unused/legacy) |  | -- |
| `demo_population_analysis_functions` | -- | Demo script | ported as demo/ | -- |
| `demo_save_SU_results` | -- | Demo script |  | -- |
| `disp_multiple_comparison_results` | `libpopulation/plotting.py`: `disp_multiple_comparison_results` | Full (1:1) | plotting.py | none (may run inside a tested caller) |
| `findcells` | -- | Not ported (unused/legacy) |  | -- |
| `formatdefaultfig` | -- | Not ported (unused/legacy) |  | -- |
| `get_session_filter` | `libpopulation/grouping.py`: `get_session_filter` | Full (1:1) | returns a dict (MATLAB: cell by mid, which errors when an end's mid is beyond every start's) | `tests/libpopulation/test_round9.py` |
| `gname2legend` | -- | Not ported (unused/legacy) |  | -- |
| `grp2coloridx` | `libtimeseries/grouping.py`: `grp2coloridx` | Full (1:1) | libtimeseries/grouping.py | none (may run inside a tested caller) |
| `grp2cols` | `libpopulation/grouping.py`: `grp2cols` | Full (1:1) | matches MATLAB | `tests/libpopulation/test_round9.py` |
| `is_sk_member` | `libpopulation/grouping.py`: `is_sk_member` | Full (1:1) | grouping.py; an empty pattern matches nothing, like MATLAB regexp (round 12) | `tests/libpopulation/test_population_plots.py` |
| `is_uk_member` | `libpopulation/grouping.py`: `is_uk_member` | Full (1:1) | grouping.py | `tests/libpopulation/test_population_plots.py` |
| `labelcells` | -- | Not ported (unused/legacy) |  | -- |
| `merge_cols` | -- | Not ported (unused/legacy) |  | -- |
| `mgrp2idx` | `libpopulation/grouping.py`: `mgrp2idx` | Full (1:1) | matches MATLAB | `tests/libpopulation/test_round9.py` |
| `normalize_by_grp` | `libpopulation/grouping.py`: `normalize_by_grp` | Full (1:1) | MATLAB errors (`1:gnumel` with a vector, open item 5); ports the intended per-group loop | `tests/libpopulation/test_round9.py` |
| `num2bingrp` | -- | Not ported (unused/legacy) |  | -- |
| `opendata` | -- | Not ported (unused/legacy) |  | -- |
| `plot_bargrp` | `libpopulation/plotting.py`: `plot_bargrp` | Partial | nonpar + par; no evalin column-index shortcut; MATLAB errors on `use_star` when a group is n.s. (`hStar` unset, line 271) -- Python just draws no star | `demo/demo_population_analysis_framework.py`<br>`demo/demo_population_functions.py`<br>`tests/libpopulation/test_population_plots.py` |
| `plot_barpair` | `libpopulation/plotting.py`: `plot_barpair` | Full (1:1) | nonpar + par (anova_rm, paired t-test); par_cond errors in MATLAB too | `demo/demo_population_analysis_framework.py`<br>`demo/demo_population_functions.py`<br>`demo/demo_timecourse_data_analysis.py`<br>`tests/libpopulation/test_population_plots.py` |
| `plot_barpair_grp` | `libpopulation/plotting.py`: `plot_barpair_grp` | Full (1:1) | both test_modes; `test_type` is declared but never read in MATLAB, so it is accepted and ignored | `demo/demo_timecourse_data_analysis.py`<br>`tests/libpopulation/test_population_plots.py` |
| `plot_histgrp` | `libpopulation/plotting.py`: `plot_histgrp` | Partial | nonparametric only | `demo/demo_population_functions.py`<br>`tests/libpopulation/test_population_plots.py`<br>`tests/libutil/test_libutil_drawrefs.py` |
| `plot_histsig` | `libpopulation/plotting.py`: `plot_histsig` | Partial | nonparametric only | `demo/demo_population_functions.py`<br>`tests/libpopulation/test_population_plots.py` |
| `plot_matrix09` | -- | Not ported (unused/legacy) |  | -- |
| `plot_multiple_xmyerr` | -- | Not ported (unused/legacy) |  | -- |
| `plot_mxmygrp` | `libpopulation/xy_plots.py`: `plot_mxmygrp` | Partial | NaN-group rows dropped from x/y too (MATLAB misaligns); jet colors approximated | `tests/libpopulation/test_round9.py` |
| `plot_mxmygrp_tr` | `libtimeseries/plotting.py`: `plot_mxmygrp_tr` | Full (1:1) | libtimeseries/plotting.py | none (may run inside a tested caller) |
| `plot_outcome_grp` | -- | Not ported (unused/legacy) |  | -- |
| `plot_psychometric` | -- | Not ported (unused/legacy) |  | -- |
| `plot_scatter` | `libpopulation/plotting.py`: `plot_scatter` | Partial | nonparametric only; no inputname labels; `grp_lim` (round 11); `show_regress_ci`, `cmap` (gP.cmap), per-group marker shapes for 3<nGrp<12 (round 12); gscatter markers/sizes/colours, 2-column grp, group-mean markers and legend placement match MATLAB (scatter style round) | `demo/demo_population_analysis_framework.py`<br>`demo/demo_population_functions.py`<br>`tests/libpopulation/test_population_plots.py`<br>`tests/libpopulation/test_scatter_style.py` |
| `plot_xmyerr` | `libpopulation/xy_plots.py`: `plot_xmyerr` | Full (1:1) | xy_plots.py | `demo/demo_population_functions.py`<br>`tests/libpopulation/test_population_plots.py` |
| `plot_xmygrp` | `libpopulation/xy_plots.py`: `plot_xmygrp` | Full (1:1) | xy_plots.py | `demo/demo_population_functions.py` |
| `plot_xyerr` | `libpopulation/xy_plots.py`: `plot_xyerr` | Full (1:1) | xy_plots.py | `demo/demo_population_functions.py`<br>`tests/libpopulation/test_population_plots.py` |
| `plot_xygrp` | `libpopulation/xy_plots.py`: `plot_xygrp` | Full (1:1) | xy_plots.py | `demo/demo_population_functions.py` |
| `plotm_mxmygrp` | -- | Not ported (unused/legacy) |  | -- |
| `plotm_scatter` | -- | Not ported (unused/legacy) |  | -- |
| `plotm_xygrp` | -- | Not ported (unused/legacy) |  | -- |
| `plotmatrix_ext` | -- | Not ported (unused/legacy) |  | -- |
| `plotsqscatter` | `libpopulation/plotting.py`: `plotsqscatter` | Full (1:1) | 'nonpar' (signrank) and 'par' (paired ttest, round 13); 'par_cond' errors in MATLAB too; default range via setlim.m | `tests/libpopulation/test_population_plots.py`<br>`tests/libtimeseries/test_round13.py` |
| `plotsqscatter_hist` | `libpopulation/plotting.py`: `plotsqscatter_hist` | Full (1:1) | slope/intercept match MATLAB to 1e-5 (MATLAB fits iteratively); bootstrap CIs use numpy RNG | `tests/libpopulation/test_round12.py` |
| `plotsqscatter_old` | -- | Not ported (unused/legacy) |  | -- |
| `polar09` | -- | Not ported (unused/legacy) |  | -- |
| `show_values` | -- | Not ported (unused/legacy) |  | -- |
| `test_same_dist` | `libpopulation/stats.py`: `test_same_dist` | Full (1:1) | nonpar + par (anova1, Tukey-Kramer multcompare); par_cond errors in MATLAB too | `tests/libpopulation/test_demo_part34.py` |
| `test_same_dist_old` | -- | Not ported (unused/legacy) |  | -- |
| `withingrpfun` | -- | Not ported (unused/legacy) |  | -- |

## 4. libbigtable (38 MATLAB files)

| MATLAB function | Python function | Porting | Missing parts / notes | Tested by |
|---|---|---|---|---|
| `AppendColsToFile` | -- | Not ported (unused/legacy) | no callers | -- |
| `ExtractUnitInfo` | `libbigtable/population_data.py`: `extract_unit_info` | Full (1:1) | population_data.extract_unit_info | `tests/libbigtable/test_bigtable.py` |
| `LoadPopulationData` | -- | Not ported (unused/legacy) | legacy | -- |
| `LoadPopulationData5Key` | `libbigtable/population_data.py`: `load_population_data` | Partial | population_data.load_population_data; no per-unit-directory branch | `demo/demo_population_analysis_framework.py`<br>`tests/libbigtable/test_bigtable.py` |
| `LoadPopulationDataKey` | `libbigtable/legacy_4key.py`: `load_population_data_key` (stub) | Not ported (unused/legacy) | **won't port (HRK 2026-12-14): 4-part-key loader; stub raises NotImplementedError** | `tests/libbigtable/test_round10.py` |
| `LoadPopulationDataKey_old` | -- | Not ported (unused/legacy) |  | -- |
| `LoadPopulationData_dataset` | -- | Not ported (unused/legacy) | no callers | -- |
| `LoadPopulationData_old` | -- | Not ported (unused/legacy) |  | -- |
| `LoadTuningCurves` | `libbigtable/legacy_4key.py`: `load_tuning_curves` (stub) | Not ported (unused/legacy) | **won't port (HRK 2026-12-14): 4-part-key loader; stub raises NotImplementedError** | `tests/libbigtable/test_round10.py` |
| `LoadTuningCurves5Key` | `libbigtable/tuning_curves.py`: `load_tuning_curves_5key` | Partial | tuning_curves.py; single .mat variable mode only | `tests/libbigtable/test_bigtable_tuning_curves.py` |
| `LoadTuningCurvesKey` | `libbigtable/legacy_4key.py`: `load_tuning_curves_key` (stub) | Not ported (unused/legacy) | **won't port (HRK 2026-12-14): 4-part-key loader; stub raises NotImplementedError** | `tests/libbigtable/test_round10.py` |
| `ReadCellData` | `libbigtable/legacy_4key.py`: `read_cell_data` (stub) | Not ported (unused/legacy) | **won't port (HRK 2026-12-14): 4-part-key loader; stub raises NotImplementedError** | `tests/libbigtable/test_round10.py` |
| `ReadCellDataByHeaders` | `libbigtable/legacy_4key.py`: `read_cell_data_by_headers` (stub) | Not ported (unused/legacy) | **won't port (HRK 2026-12-14): 4-part-key loader; stub raises NotImplementedError** | `tests/libbigtable/test_round10.py` |
| `ReadCellDataKey` | `libbigtable/population_data.py`: `read_cell_data_key` | Full (1:1) | population_data.read_cell_data_key | `demo/demo_population_analysis_framework.py`<br>`tests/libbigtable/test_bigtable.py` |
| `ReadCellDataKey_old` | -- | Not ported (unused/legacy) |  | -- |
| `ReadDataFileHeader` | `libbigtable/legacy_4key.py`: `read_data_file_header` (stub) | Not ported (unused/legacy) | **won't port (HRK 2026-12-14): 4-part-key loader; stub raises NotImplementedError** | `tests/libbigtable/test_round10.py` |
| `SaveResults` | `libbigtable/population_data.py`: `save_results` | Full (1:1) | writes %.5g like MATLAB's dlmwrite (was .10g until 2026-12-16) | `demo/demo_population_analysis_framework.py`<br>`tests/libbigtable/test_bigtable.py` |
| `StoreResults` | `libbigtable/population_data.py`: `store_results` | Partial | ONE_FILE mode only | `tests/libbigtable/test_bigtable.py` |
| `TC2array` | `libbigtable/table_utils.py`: `tc2array` | Full (1:1) | matches MATLAB | `tests/libbigtable/test_round10.py` |
| `WriteData` | `libbigtable/table_utils.py`: `write_data` | Full (1:1) | output bytes match MATLAB (dlmwrite %.5g) | `tests/libbigtable/test_round10.py` |
| `add_pcd_col` | `libbigtable/table_utils.py`: `add_pcd_col` | Partial | returns a new PopulationData instead of editing the base workspace | `tests/libbigtable/test_round10.py` |
| `addcol2datfile` | -- | Not ported (unused/legacy) | no callers | -- |
| `demo_save_results_load_bigtable` | -- | Demo script |  | -- |
| `generate_header` | `libbigtable/table_utils.py`: `generate_header` | Full (1:1) | MATLAB ignores prefix; kept | `tests/libbigtable/test_round10.py` |
| `get_datanames` | `libbigtable/tabular_dataset.py`: `get_datanames` | Full (1:1) | tabular_dataset.py | `tests/libbigtable/test_bigtable_tabular_dataset.py` |
| `get_datanames_col` | `libbigtable/tabular_dataset.py`: `get_datanames_col` | Full (1:1) | tabular_dataset.py | `tests/libbigtable/test_bigtable_tabular_dataset.py` |
| `load_key` | -- | Not ported (unused/legacy) | no callers | -- |
| `load_population_data_table` | -- | Not ported (unused/legacy) | no callers | -- |
| `load_tabular_dataset_info` | `libbigtable/tabular_dataset.py`: `load_tabular_dataset_info` | Full (1:1) | tabular_dataset.py | `tests/libbigtable/test_bigtable_tabular_dataset.py` |
| `pd2array` | -- | Not ported (unused/legacy) | no callers | -- |
| `pd2cols` | `libbigtable/pd2cols.py`: `pd2cols` | Full (1:1) | pd2cols.py | none (may run inside a tested caller) |
| `pd2per_animal_sb_session` | `libbigtable/pd2sessiondata.py`: `pd2per_animal_sb_session` | Full (1:1) | pd2sessiondata.py | none (may run inside a tested caller) |
| `pd2sessiondata` | `libbigtable/pd2sessiondata.py`: `pd2sessiondata` | Full (1:1) | pd2sessiondata.py | none (may run inside a tested caller) |
| `pd2tb` | `libbigtable/table_utils.py`: `pd2tb` | Partial | cell-grid input only (no MATLAB table in/out); values match MATLAB | `tests/libbigtable/test_round10.py` |
| `save_key` | `table_utils.save_key` (stub) | Not ported (unused/legacy) | **won't port (HRK 2026-12-14)**: only used by legacy save_psth; stub raises NotImplementedError | tests/libbigtable/test_round10.py |
| `save_table` | `libbigtable/table_utils.py`: `save_table` | Partial | column names + values instead of a table; unitkey/analysis_dir passed in instead of global data | `tests/libbigtable/test_round10.py` |
| `transfer_beh_to_neurons` | `libbigtable/population_data.py`: `transfer_beh_to_neurons` | Full (1:1) | population_data.py | `tests/libbigtable/test_bigtable.py` |
| `trim2table` | `libbigtable/tabular_dataset.py`: `load_tabular_dataset_info` | Full (1:1) | folded into load_tabular_dataset_info | `tests/libbigtable/test_bigtable_tabular_dataset.py` |

## 5. libff (4 MATLAB files)

| MATLAB file | Python | Level | Notes | Test |
|---|---|---|---|---|
| `demo_photometry_preprocessing` | `demo/demo_photometry_preprocessing.py` | Demo script | debug figure, compared in `validation/demo/demo_photometry_preprocessing.html` | -- |
| `get_photometry_baseline` | `libff/photometry.py`: `get_photometry_baseline` | Full (1:1) | `data.tr`/`data.motor_time`/protocol globals passed as arguments (`ignore_trials=False` for VR_FREEMOVE_WO_REW); debug plot raises NotImplementedError | `tests/libff/test_libff.py` |
| `get_photometry_baseline_simple` | `libff/photometry.py`: `get_photometry_baseline_simple` | Full (1:1) | MATLAB prctile = numpy 'hazen' | `tests/libff/test_libff.py` |
| `preprocess_photometry` | `libff/photometry.py`: `preprocess_photometry` | Full (1:1) | DSP `fdesign.notch` = `scipy.signal.iirnotch(60, 10, 1000)`; matches MATLAB on the example signal (all 6 rows) | `tests/libff/test_libff.py` |
