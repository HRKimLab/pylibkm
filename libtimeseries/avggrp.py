# Produces PsthMD.mean/sem/std/numel as [Time, Neuron, Group] -- see
# CLAUDE.md for why that's a different axis order than analyze_state_space
# expects, and for the grpid (1-based, NaN=invalid) convention.
from dataclasses import dataclass, field

import numpy as np

from .grouping import grp2coloridx


@dataclass
class PsthMD:
    """Port of the psth struct produced by compute_avggrpTNC.m.

    mean/sem/std/numel have shape [nTime, nNeuron, nGroup].
    rate_rsp (trial-to-trial, time-resampled) has shape [nTime, nNeuron, nTrial].
    Statistical-testing fields (pDiff, pBaseDiff, roc) are intentionally not
    computed in this port -- see task scoping notes -- and are left as None.
    """

    x: np.ndarray
    mean: np.ndarray
    sem: np.ndarray
    std: np.ndarray
    numel: np.ndarray
    gname: np.ndarray
    gnumel: np.ndarray
    n_grp: np.ndarray
    rate_rsp: np.ndarray
    grp: np.ndarray
    grpid: np.ndarray
    cmap: np.ndarray
    n_color: int
    idx_sorted_by_num: np.ndarray
    resample_bin: int
    array_rsp: np.ndarray | None = None
    ginfo: object | None = None
    win_len: float = float("nan")
    pDiff: np.ndarray | None = None
    pBaseDiff: np.ndarray | None = None
    roc: np.ndarray | None = None
    type: str = "MD"


def compute_avggrp_tnc(
    x,
    rate_rsp,
    grp,
    *,
    grp_lim: int = 10,
    valid_x_crit: float = 0.5,
    resample_bin: int = 10,
) -> PsthMD:
    """Port of libtimeseries/compute_avggrpTNC.m (test_diff/roc omitted).

    x : array [nTime] (seconds)
    rate_rsp : array [nTime, nNeuron, nTrial]
    grp : array [nTrial] or [nTrial, nCol] grouping variable(s)
    """
    x = np.asarray(x, dtype=float).ravel()
    rate_rsp = np.asarray(rate_rsp, dtype=float)
    n_time, n_neuron, n_trial = rate_rsp.shape

    ginfo = grp2coloridx(grp, grp_lim)
    grpid = ginfo.grp_idx
    n_color = ginfo.n_color

    if n_trial == 1:
        mean_rsp = rate_rsp.copy()
        sem_rsp = np.zeros_like(rate_rsp)
        std_rsp = np.zeros_like(rate_rsp)
        numel_rsp = np.ones_like(rate_rsp)
    else:
        mean_rsp = np.full((n_time, n_neuron, n_color), np.nan)
        std_rsp = np.full((n_time, n_neuron, n_color), np.nan)
        numel_rsp = np.full((n_time, n_neuron, n_color), np.nan)

        for i_g in range(1, n_color + 1):
            trial_mask = grpid == i_g
            group_data = rate_rsp[:, :, trial_mask]  # [nTime, nNeuron, nTrialInGroup]
            n_valid = np.sum(~np.isnan(group_data), axis=2)  # [nTime, nNeuron]
            numel_rsp[:, :, i_g - 1] = n_valid

            thresh = np.max(n_valid, axis=0, keepdims=True) * valid_x_crit  # [1, nNeuron]
            valid_t = n_valid > thresh  # [nTime, nNeuron]

            for i_n in range(n_neuron):
                vt = valid_t[:, i_n]
                if not np.any(vt):
                    continue
                sub = group_data[vt, i_n, :]  # [nValidTime, nTrialInGroup]
                mean_rsp[vt, i_n, i_g - 1] = np.nanmean(sub, axis=1)
                # MATLAB's std/nanstd special-cases a single valid sample to 0
                # (not NaN, which is what numpy's ddof=1 nanstd would give).
                n_valid_per_row = np.sum(~np.isnan(sub), axis=1)
                with np.errstate(invalid="ignore"):
                    std_vals = np.nanstd(sub, axis=1, ddof=1)
                std_vals = np.where(n_valid_per_row <= 1, 0.0, std_vals)
                std_rsp[vt, i_n, i_g - 1] = std_vals

        sem_rsp = std_rsp / np.sqrt(numel_rsp)

    # NOTE: the MATLAB source's `idx_sorted_by_num` computation collapses to a
    # near no-op due to an operator-order slip (nanmean over the group dim
    # before transposing an already-squeezed array). We instead sort groups
    # by total valid-sample count, matching the documented intent (draw
    # low-n groups first) and the behavior of the non-MD compute_avggrp.m.
    total_numel = np.nansum(numel_rsp, axis=(0, 1))  # [nColor]
    idx_sorted_by_num = np.argsort(total_numel) + 1  # 1-based group ids, ascending by n

    n_grp = ginfo.gnumel

    x_interval = 1000.0 / resample_bin
    if resample_bin > 1 and n_time > 1 and (x[1] - x[0]) < 0.002:
        resample_start_idx = int(np.argmin(np.abs(x[:10] * 1000 - np.round(x[:10] * 100) * 10)))
        mean_rsp = mean_rsp[resample_start_idx::resample_bin]
        sem_rsp = sem_rsp[resample_start_idx::resample_bin]
        std_rsp = std_rsp[resample_start_idx::resample_bin]
        numel_rsp = numel_rsp[resample_start_idx::resample_bin]
        rate_rsp = rate_rsp[resample_start_idx::resample_bin]
        x = x[resample_start_idx::resample_bin]

    x = np.round(x * x_interval) / x_interval

    return PsthMD(
        x=x,
        mean=mean_rsp,
        sem=sem_rsp,
        std=std_rsp,
        numel=numel_rsp,
        gname=ginfo.gname,
        gnumel=ginfo.gnumel,
        n_grp=n_grp,
        rate_rsp=rate_rsp,
        grp=np.asarray(grp, dtype=float),
        grpid=grpid,
        cmap=ginfo.cmap,
        n_color=n_color,
        idx_sorted_by_num=idx_sorted_by_num,
        resample_bin=resample_bin,
    )


def _resample_start_idx(x: np.ndarray) -> int:
    """Shared by compute_avggrp.m's test_diff loop bounds and its own
    later psth-resampling step -- both use this exact formula on the
    same x, so it's computed once here and reused for both."""
    return int(np.argmin(np.abs(x[:10] * 1000 - np.round(x[:10] * 100) * 10)))


def _compute_test_diff(
    x: np.ndarray,
    rate_rsp: np.ndarray,
    grpid: np.ndarray,
    n_color: int,
    *,
    test_type: str,
    btw_grp_test: str,
    x_base,
    base_rsp,
    test_bin,
    resample_start_idx: int,
    FDR=None,
) -> tuple[np.ndarray, np.ndarray]:
    """Port of compute_avggrp.m's test_diff branch (lines ~121-270, minus
    the FDR correction -- see compute_avggrp's own docstring). Computes
    (pDiff [nTime], pBaseDiff [nColor, nTime]) at ~0.1s intervals (or
    every `test_bin`-th sample if given), matching real MATLAB's
    resample_start_idx:nSkip:nTime loop bounds exactly -- everything
    outside that stride stays NaN, same as real MATLAB.
    """
    from libpopulation.stats import anova1, anova_rm, fdr_bh, friedman_test, kruskalwallis, ranksum, signrank, ttest2, ttest_1samp, ttest_paired

    n_time = x.size
    p_diff = np.full(n_time, np.nan)
    p_base_diff = np.full((n_color, n_time), np.nan)

    if not np.any(~np.isnan(rate_rsp)):
        return p_diff, p_base_diff

    n_skip = test_bin if test_bin is not None else max(1, round(0.1 / (x[1] - x[0])))
    time_idx = range(resample_start_idx, n_time, n_skip)

    x_base_arr = np.atleast_1d(np.asarray(x_base, dtype=float))

    def _base_for_group(grp_mask, i_c):
        if base_rsp is not None:
            return np.asarray(base_rsp, dtype=float)[grp_mask]
        if x_base_arr.size == 1:
            b_x = x == x_base_arr[0]
            if not b_x.any():
                # no sample exactly at x_base: MATLAB's N-by-0 baseline makes
                # diff_vals empty (implicit expansion), so pBaseDiff stays NaN
                return None
            return rate_rsp[grp_mask][:, b_x].ravel()
        lo, hi = x_base_arr
        b_win = (x >= lo) & (x < hi)
        with np.errstate(invalid="ignore"):
            return np.nanmean(rate_rsp[grp_mask][:, b_win], axis=1)

    # difference relative to baseline, per group
    for i_g in range(1, n_color + 1):
        grp_mask = grpid == i_g
        for i_c in time_idx:
            base_rsp_g = _base_for_group(grp_mask, i_c)
            if base_rsp_g is None:
                continue
            diff_vals = rate_rsp[grp_mask, i_c] - base_rsp_g
            diff_vals = diff_vals[~np.isnan(diff_vals)]
            if diff_vals.size == 0:
                continue
            if test_type == "nonpar":
                p_base_diff[i_g - 1, i_c] = signrank(diff_vals)
            elif test_type == "par":
                p_base_diff[i_g - 1, i_c] = ttest_1samp(diff_vals)
            else:
                raise ValueError(f"Unknown test_type: {test_type}")
        if FDR is not None:
            # Benjamini & Hochberg on the whole full-resolution row (NaNs included,
            # as MATLAB passes them), compute_avggrp.m:151-156
            p_base_diff[i_g - 1, :] = fdr_bh(p_base_diff[i_g - 1, :], FDR, "pdep")[3]

    # difference between groups
    def _grp_vals(g, i_c):
        v = rate_rsp[grpid == g, i_c]
        return v[~np.isnan(v)]

    if btw_grp_test == "unpaired":
        if test_type == "nonpar":
            if n_color == 2:
                for i_c in time_idx:
                    g1, g2 = _grp_vals(1, i_c), _grp_vals(2, i_c)
                    if g1.size > 0 and g2.size > 0:
                        p_diff[i_c] = ranksum(g1, g2)
            elif n_color > 2:
                for i_c in time_idx:
                    p_diff[i_c] = kruskalwallis(*(rate_rsp[grpid == g, i_c] for g in range(1, n_color + 1)))
        elif test_type == "par":
            if n_color == 2:
                for i_c in time_idx:
                    g1, g2 = _grp_vals(1, i_c), _grp_vals(2, i_c)
                    if g1.size > 0 and g2.size > 0:
                        p_diff[i_c] = ttest2(g1, g2)
            elif n_color > 2:
                for i_c in time_idx:
                    p_diff[i_c] = anova1(*(rate_rsp[grpid == g, i_c] for g in range(1, n_color + 1)))
        else:
            raise ValueError(f"Unknown test_type: {test_type}")
    elif btw_grp_test == "paired":
        if test_type == "nonpar":
            if n_color == 2:
                assert np.count_nonzero(grpid == 1) == np.count_nonzero(grpid == 2), "# of groups should match in paired test"
                for i_c in time_idx:
                    g1, g2 = _grp_vals(1, i_c), _grp_vals(2, i_c)
                    # compute_avggrp.m:204-208: different non-NaN counts -> pDiff = NaN
                    if g1.size > 0 and g2.size > 0 and g1.size == g2.size:
                        p_diff[i_c] = signrank(g1, g2)
            elif n_color > 2:
                for i_c in time_idx:
                    rate_paired = np.stack([rate_rsp[grpid == g, i_c] for g in range(1, n_color + 1)], axis=1)
                    p_diff[i_c] = np.nan if np.any(np.isnan(rate_paired)) else friedman_test(rate_paired)
        elif test_type == "par":
            if n_color == 2:
                assert np.count_nonzero(grpid == 1) == np.count_nonzero(grpid == 2), "# of groups should match in paired test"
                for i_c in time_idx:
                    g1, g2 = _grp_vals(1, i_c), _grp_vals(2, i_c)
                    if g1.size > 0 and g2.size > 0:
                        p_diff[i_c] = ttest_paired(g1, g2)
            elif n_color > 2:
                # MATLAB builds [nTrial/nGroup, nGroup] and calls anova_rm; it asserts
                # every group has exactly numel(grpid)/max(grpid) trials (so every
                # trial must belong to a group). MATLAB warns 'ANOVA_RM is not tested
                # thoroughly' here.
                n_per = grpid.size / n_color
                for g in range(1, n_color + 1):
                    assert np.count_nonzero(grpid == g) == n_per, "array creation for paired test failed"
                for i_c in time_idx:
                    rate_paired = np.stack([rate_rsp[grpid == g, i_c] for g in range(1, n_color + 1)], axis=1)
                    p_diff[i_c] = anova_rm(rate_paired)[0]
        else:
            raise ValueError(f"Unknown test_type: {test_type}")
    else:
        raise ValueError(f"Unknown between-group test type: {btw_grp_test}")

    if FDR is not None:
        p_diff = fdr_bh(p_diff, FDR, "pdep")[3]  # compute_avggrp.m:267-272
    return p_diff, p_base_diff


@dataclass
class Psth:
    """Port of the psth struct produced by compute_avggrp.m (non-MD,
    single-channel -- distinct from PsthMD's [Time,Neuron,...] shapes).

    mean/sem/std/numel have shape [nGroup, nTime].
    rate_rsp (trial-to-trial, time-resampled) has shape [nTrial, nTime].

    test_diff/pDiff/pBaseDiff (nonpar: signrank/ranksum/kruskalwallis/
    friedman; par: ttest/ttest2/anova1/anova_rm), FDR correction and roc
    (auROC) are computed -- only 3-way anovan/test_timediff is excluded.
    """

    x: np.ndarray
    mean: np.ndarray
    sem: np.ndarray
    std: np.ndarray
    numel: np.ndarray
    gname: np.ndarray
    gnumel: np.ndarray
    n_grp: np.ndarray
    rate_rsp: np.ndarray
    grp: np.ndarray
    grpid: np.ndarray
    cmap: np.ndarray
    n_color: int
    idx_sorted_by_num: np.ndarray
    resample_bin: int
    array_rsp: np.ndarray | None = None
    pDiff: np.ndarray | None = None
    pBaseDiff: np.ndarray | None = None
    roc: np.ndarray | None = None
    p2: np.ndarray | None = None
    win_len: float = float("nan")
    ginfo: object | None = None
    # Per-group median event timing (seconds), keyed by event name --
    # matches plot_timecourse.m's `psth.event = m_sEvents` (a MATLAB table
    # there; a dict here, one array per event name, indexed by group in
    # the same order as `gname`). Populated by plot_timecourse() when
    # event/event_header are given -- see plot_timecourse.py. Left None
    # when loading a real MATLAB file whose `event` field is an MCOS
    # `table` object (opaque to scipy) -- see psth_io.py:dict_to_psth.
    event: dict[str, np.ndarray] | None = None


def compute_avggrp(
    x,
    rate_rsp,
    grp,
    *,
    grp_lim: int = 10,
    valid_x_crit: float = 0.5,
    resample_bin: int = 10,
    estimator="mean",
    test_diff: bool = False,
    test_type: str = "nonpar",
    btw_grp_test: str = "unpaired",
    x_base=(-1.0, 0.0),
    base_rsp=None,
    test_bin=None,
    test_timediff: bool = False,
    roc=False,
    roc_base_grpid=None,
    FDR=None,
) -> Psth:
    """Port of libtimeseries/compute_avggrp.m.

    test_diff (nonpar: signrank/ranksum/kruskalwallis/friedman; par:
    ttest/ttest2/anova1) is now ported -- see `_compute_test_diff` for
    the exact per-branch dispatch, matching real MATLAB's
    resample_start_idx:nSkip:nTime sparse-testing stride (only every
    ~0.1s by default, not every timepoint). `btw_grp_test='paired'` with
    `test_type='par'` and >2 groups uses `anova_rm` (km_export/anova_rm.m).
    `FDR` applies Benjamini-Hochberg (`fdr_bh`, 'pdep') to each pBaseDiff
    row and to pDiff; `roc`/`roc_base_grpid` fill `psth.roc` via `auROC`.
    All validated against MATLAB (tests/fixtures/ref_anovarm_fdr_roc.mat).

    Still NOT ported (raises `NotImplementedError`): `test_timediff`
    (3-way `anovan`, `p2` stays `NaN`) -- see CLAUDE.md.

    x : array [nTime] (seconds)
    rate_rsp : array [nTrial, nTime]
    grp : array [nTrial] or [nTrial, nCol] grouping variable(s); NaN marks
        trials to exclude (matches the MATLAB source's documented contract:
        the caller nulls grp for invalid trigger/trial windows)
    estimator : 'mean', or a 0-100 percentile value (matches MATLAB's
        prctile(...,estimator,1) branch -- a central-tendency choice, not a
        statistical test)
    """
    if test_timediff:
        raise NotImplementedError("compute_avggrp: test_timediff (3-way anovan) is not ported -- see CLAUDE.md")

    x = np.asarray(x, dtype=float).ravel()
    rate_rsp = np.asarray(rate_rsp, dtype=float)
    n_trial, n_time = rate_rsp.shape

    ginfo = grp2coloridx(grp, grp_lim)
    grpid = ginfo.grp_idx

    if n_trial == 1:
        mean_rsp = rate_rsp.copy()
        sem_rsp = np.zeros_like(rate_rsp)
        std_rsp = np.zeros_like(rate_rsp)
        numel_rsp = np.ones_like(rate_rsp)
    else:
        unq_gid = np.unique(grpid[~np.isnan(grpid)])
        n_g = unq_gid.size
        mean_rsp = np.full((n_g, n_time), np.nan)
        std_rsp = np.full((n_g, n_time), np.nan)
        numel_rsp = np.full((n_g, n_time), np.nan)

        for i_g, g_val in enumerate(unq_gid):
            group_data = rate_rsp[grpid == g_val, :]  # [nTrialInGroup, nTime]
            n_valid = np.sum(~np.isnan(group_data), axis=0)  # [nTime]
            numel_rsp[i_g, :] = n_valid
            # use '>' (not '>=') so a valid_x_crit of exactly 0.5 excludes
            # the 1-of-2-valid case, matching the MATLAB source
            valid_t = n_valid > (np.max(n_valid) * valid_x_crit)
            if not np.any(valid_t):
                continue

            sub = group_data[:, valid_t]
            if isinstance(estimator, str):
                if estimator != "mean":
                    # MATLAB (compute_avggrp.m:80-82) leaves the mean NaN for any other string
                    raise ValueError(f"estimator must be 'mean' or a percentile (0-100), not {estimator!r}")
                mean_rsp[i_g, valid_t] = np.nanmean(sub, axis=0)
            else:
                # MATLAB's prctile treats the i-th order statistic as the
                # 100*(i-0.5)/n percentile -- NumPy's default 'linear'
                # method uses a different formula (100*(i-1)/(n-1)); 'hazen'
                # is NumPy's name for MATLAB's definition.
                mean_rsp[i_g, valid_t] = np.nanpercentile(sub, estimator, axis=0, method="hazen")

            # MATLAB's std/nanstd special-cases a single valid sample to 0
            # (not NaN, which is what numpy's ddof=1 nanstd would give).
            n_valid_sub = np.sum(~np.isnan(sub), axis=0)
            with np.errstate(invalid="ignore"):
                std_vals = np.nanstd(sub, axis=0, ddof=1)
            std_rsp[i_g, valid_t] = np.where(n_valid_sub <= 1, 0.0, std_vals)

        sem_rsp = std_rsp / np.sqrt(numel_rsp)

    # Unlike compute_avggrpTNC.m's buggy idx_sorted_by_num (see avggrp_tnc's
    # comment above), compute_avggrp.m's version is already correct: sort
    # groups by total valid-sample count, ascending. Direct 1:1 port.
    idx_sorted_by_num = np.argsort(np.nansum(numel_rsp, axis=1)) + 1

    n_grp = ginfo.gnumel

    # test_diff runs on the full-resolution rate_rsp/x, BEFORE the
    # resample_bin-based downsampling below -- matching real MATLAB's own
    # ordering exactly. pDiff/pBaseDiff then get swept up in that same
    # downsampling step afterward (they're "same size as x" fields, same
    # as mean/sem/std/numel), which is why they end up sparser than the
    # already-sparse ~0.1s test stride: only points that survive both the
    # nSkip test-stride AND the resample_bin output-stride keep a value.
    p_diff = np.full(n_time, np.nan)
    p_base_diff = np.full((ginfo.n_color, n_time), np.nan)
    if test_diff:
        p_diff, p_base_diff = _compute_test_diff(
            x, rate_rsp, grpid, ginfo.n_color,
            test_type=test_type, btw_grp_test=btw_grp_test, x_base=x_base,
            base_rsp=base_rsp, test_bin=test_bin,
            resample_start_idx=_resample_start_idx(x), FDR=FDR,
        )

    x_interval = 1000.0 / resample_bin
    if resample_bin > 1 and n_time > 1 and (x[1] - x[0]) < 0.002:
        resample_start_idx = _resample_start_idx(x)
        mean_rsp = mean_rsp[:, resample_start_idx::resample_bin]
        sem_rsp = sem_rsp[:, resample_start_idx::resample_bin]
        std_rsp = std_rsp[:, resample_start_idx::resample_bin]
        numel_rsp = numel_rsp[:, resample_start_idx::resample_bin]
        rate_rsp = rate_rsp[:, resample_start_idx::resample_bin]
        p_diff = p_diff[resample_start_idx::resample_bin]
        p_base_diff = p_base_diff[:, resample_start_idx::resample_bin]
        x = x[resample_start_idx::resample_bin]

    x = np.round(x * x_interval) / x_interval

    # ROC after resampling (compute_avggrp.m:329-364): auROC of each group's
    # responses vs. a baseline pooled over ALL trials (or vs. group
    # roc_base_grpid at the same timepoint).
    roc_arr = None
    if roc:
        from libpopulation.stats import auroc

        x_base_arr = np.atleast_1d(np.asarray(x_base, dtype=float))
        roc_arr = np.full((ginfo.n_color, x.size), np.nan)
        for i_g in range(1, ginfo.n_color + 1):
            if base_rsp is not None:
                base_g = np.asarray(base_rsp, dtype=float)
            elif x_base_arr.size == 1:
                base_g = rate_rsp[:, x == x_base_arr[0]]
            else:
                base_g = rate_rsp[:, (x >= x_base_arr[0]) & (x < x_base_arr[1])]
            base_g = base_g.ravel(order="F")
            for i_c in range(rate_rsp.shape[1]):
                if roc_base_grpid is not None:
                    base_g = rate_rsp[grpid == roc_base_grpid, i_c]
                roc_arr[i_g - 1, i_c] = auroc(rate_rsp[grpid == i_g, i_c], base_g)

    return Psth(
        x=x,
        mean=mean_rsp,
        sem=sem_rsp,
        std=std_rsp,
        numel=numel_rsp,
        gname=ginfo.gname,
        gnumel=ginfo.gnumel,
        n_grp=n_grp,
        rate_rsp=rate_rsp,
        grp=np.asarray(grp, dtype=float),
        grpid=grpid,
        cmap=ginfo.cmap,
        n_color=ginfo.n_color,
        idx_sorted_by_num=idx_sorted_by_num,
        resample_bin=resample_bin,
        pDiff=p_diff,
        pBaseDiff=p_base_diff,
        roc=roc_arr,
    )
