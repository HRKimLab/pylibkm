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


@dataclass
class Psth:
    """Port of the psth struct produced by compute_avggrp.m (non-MD,
    single-channel -- distinct from PsthMD's [Time,Neuron,...] shapes).

    mean/sem/std/numel have shape [nGroup, nTime].
    rate_rsp (trial-to-trial, time-resampled) has shape [nTrial, nTime].

    Statistical-testing fields are intentionally not computed in this port
    (test_diff/pDiff/pBaseDiff, the paired friedman/anova_rm branch,
    3-way anovan/test_timediff, auROC, and Benjamini-Hochberg FDR
    correction -- see CLAUDE.md "Scope: what's intentionally not ported")
    and are left as None.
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
) -> Psth:
    """Port of libtimeseries/compute_avggrp.m -- non-statistical-testing
    fields only. test_diff/pDiff/pBaseDiff/roc/FDR (signrank, ranksum,
    kruskalwallis, ttest/ttest2, anova1, friedman/anova_rm, anovan, auROC,
    fdr_bh) are NOT ported -- see the Psth docstring and CLAUDE.md.

    x : array [nTime] (seconds)
    rate_rsp : array [nTrial, nTime]
    grp : array [nTrial] or [nTrial, nCol] grouping variable(s); NaN marks
        trials to exclude (matches the MATLAB source's documented contract:
        the caller nulls grp for invalid trigger/trial windows)
    estimator : 'mean', or a 0-100 percentile value (matches MATLAB's
        prctile(...,estimator,1) branch -- a central-tendency choice, not a
        statistical test)
    """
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
            if estimator == "mean":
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

    x_interval = 1000.0 / resample_bin
    if resample_bin > 1 and n_time > 1 and (x[1] - x[0]) < 0.002:
        resample_start_idx = int(np.argmin(np.abs(x[:10] * 1000 - np.round(x[:10] * 100) * 10)))
        mean_rsp = mean_rsp[:, resample_start_idx::resample_bin]
        sem_rsp = sem_rsp[:, resample_start_idx::resample_bin]
        std_rsp = std_rsp[:, resample_start_idx::resample_bin]
        numel_rsp = numel_rsp[:, resample_start_idx::resample_bin]
        rate_rsp = rate_rsp[:, resample_start_idx::resample_bin]
        x = x[resample_start_idx::resample_bin]

    x = np.round(x * x_interval) / x_interval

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
    )
