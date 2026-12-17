# Port of libkm/libtimeseries/psth2time.m, psth2rate.m, mpsths2rate.m --
# rate/response quantification from already-computed Psth structs (as
# opposed to rate.py's compute_rate*, which computes psths from raw
# spike/behavior streams). First real caller in this port:
# protocol_specific/DARamping/pop_DA_Uncertainty.py.
from __future__ import annotations

import warnings
from collections import Counter

import numpy as np

from .avggrp import Psth


def psth2time(psth: Psth, trigger, win: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Port of psth2time.m: expand `trigger` (a scalar seconds offset, an
    array of per-group offsets, or an event-header name string looked up
    in psth.event) to one offset per group, then add `win` ([1,2] or
    [n_grp,2]) to get an absolute [n_grp,2] time window per group."""
    n_grp = psth.mean.shape[0]

    if isinstance(trigger, str):
        if psth.event is None or trigger not in psth.event:
            raise ValueError(f"psth.event has no column {trigger!r} (event=None or missing key)")
        trig_out = np.atleast_1d(psth.event[trigger]).astype(float)
    else:
        trig_arr = np.atleast_1d(np.asarray(trigger, dtype=float))
        if trig_arr.size == 1:
            trig_out = np.full(n_grp, trig_arr.item())
        elif trig_arr.size == n_grp:
            trig_out = trig_arr
        else:
            raise ValueError(f"trigger size ({trig_arr.size}) must be 1 or n_grp ({n_grp})")

    if trig_out.shape[0] != n_grp:
        raise ValueError("sTrigger size ~= nG")

    win = np.atleast_2d(np.asarray(win, dtype=float))
    if win.shape[0] == 1:
        win = np.repeat(win, n_grp, axis=0)
    if win.shape[0] != n_grp:
        raise ValueError("sWin should have 1 row or # of rows same as psth groups")

    win_out = trig_out[:, None] + win
    return trig_out, win_out


def psth2rate(psth: Psth, trigger, win: np.ndarray, func=None, trial_data: bool = False, *, grp_idx=None):
    """Port of psth2rate.m: the default (`otherwise`, a callable) branch and
    the string keywords 'peaktime' (x of the max of psth.mean in the window)
    and 'peak' (that max). 'dy'/'sum' raise NotImplementedError.
    Returns mean_rate, shape [n_grp].

    `trial_data=True` (MATLAB's bTrialData) returns (mean_rate, trial_rate):
    trial_rate[i] is func (or the max, for 'peak') of psth.rate_rsp row i over
    that trial's group window; NaN for trials whose group is NaN. MATLAB
    takes the group of each trial from psth.ginfo.grp_idx (callers set it,
    e.g. `pop.ginfo.grp_idx = pop.grp`); pass it as `grp_idx` (1-based), or
    it is read from psth.ginfo['grp_idx']. For 'peaktime' MATLAB leaves
    trial_rate empty, so it is an empty array here.
    """
    if isinstance(func, str):
        if func not in ("peaktime", "peak"):
            raise NotImplementedError(f"psth2rate func={func!r} is not ported (only 'peaktime'/'peak' or a callable)")
        mean_rate, b_v = _psth2rate_peak(psth, trigger, win, func)
        if not trial_data:
            return mean_rate
        if func == "peaktime":
            return mean_rate, np.array([])
        return mean_rate, _trial_rate(psth, b_v, np.nanmax, grp_idx)
    if func is None:
        func = lambda x: np.nanmean(x)  # noqa: E731 -- matches MATLAB's @(x) nanmean(x,2) default

    n_grp = psth.mean.shape[0]
    _trig, win_expanded = psth2time(psth, trigger, win)

    mean_rate = np.full(n_grp, np.nan)
    x = np.ravel(psth.x)
    b_v_all = np.zeros((n_grp, x.size), bool)
    for i_g in range(n_grp):
        lo, hi = win_expanded[i_g]
        if np.isnan(lo) and np.isnan(hi):
            continue
        b_v = (x >= lo) & (x < hi)
        b_vn = psth.numel[i_g, :] > (psth.n_grp[i_g] / 3)
        b_v = b_v & b_vn
        b_v_all[i_g] = b_v
        if not np.any(b_v):
            continue
        mean_rate[i_g] = func(psth.mean[i_g, b_v])
    if not trial_data:
        return mean_rate
    return mean_rate, _trial_rate(psth, b_v_all, func, grp_idx)


def _trial_rate(psth, b_v, func, grp_idx):
    rr = getattr(psth, "rate_rsp", None)
    if rr is None or np.size(rr) == 0:
        return np.array([])
    if grp_idx is None:
        gi = getattr(psth, "ginfo", None)
        grp_idx = gi.get("grp_idx") if isinstance(gi, dict) else getattr(gi, "grp_idx", None)
        if grp_idx is None:
            raise ValueError("psth2rate(trial_data=True) needs grp_idx (MATLAB's psth.ginfo.grp_idx)")
    rr = np.array(np.atleast_2d(rr), dtype=float)
    grp_idx = np.asarray(grp_idx, dtype=float).ravel()
    out = np.full(rr.shape[0], np.nan)
    for i_t in range(rr.shape[0]):
        if np.isnan(grp_idx[i_t]):
            continue
        row = rr[i_t].copy()
        row[~b_v[int(grp_idx[i_t]) - 1]] = np.nan
        with np.errstate(all="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            out[i_t] = func(row)
    return out


def _psth2rate_peak(psth: Psth, trigger, win, kind: str):
    """psth2rate.m 'peaktime'/'peak' cases: NaN outside the valid window
    (same window + numel > n_grp/3 rule as the default branch), then nanmax
    per group. An all-NaN group gives NaN for both. Also returns the valid
    mask [n_grp, n_x]."""
    _trig, win_expanded = psth2time(psth, trigger, win)
    x = np.ravel(psth.x)
    tmp = np.array(psth.mean, dtype=float)
    b_v_all = np.zeros(tmp.shape, bool)
    for i_g in range(tmp.shape[0]):
        lo, hi = win_expanded[i_g]
        b_v = np.zeros(x.shape, bool) if (np.isnan(lo) and np.isnan(hi)) else (x >= lo) & (x < hi)
        b_v &= psth.numel[i_g, :] > (psth.n_grp[i_g] / 3)
        b_v_all[i_g] = b_v
        tmp[i_g, ~b_v] = np.nan
    out = np.full(tmp.shape[0], np.nan)
    for i_g, row in enumerate(tmp):
        if np.all(np.isnan(row)):
            continue
        i_m = int(np.nanargmax(row))  # first max, like MATLAB max
        out[i_g] = x[i_m] if kind == "peaktime" else row[i_m]
    return out, b_v_all


def mpsths2rate(cpsth: dict, trigger, win, func=None) -> np.ndarray:
    """Port of mpsths2rate.m: quantify every psth in `cpsth` over a fixed
    time window, returning a [n_psth, n_grp] rate array (n_grp = the most
    common group count across all psths -- psths with a different group
    count are skipped, matching real MATLAB's `mode(n_grps)` behavior)."""
    names = list(cpsth.keys())
    n_f = len(names)
    n_grps = np.array([cpsth[name].mean.shape[0] for name in names])
    n_g = Counter(n_grps.tolist()).most_common(1)[0][0] if n_f else 0

    rate = np.full((n_f, n_g), np.nan)
    for i_f, name in enumerate(names):
        if n_grps[i_f] != n_g:
            continue
        rate[i_f, :] = psth2rate(cpsth[name], trigger, win, func)
    return rate


def psth2tuningfunc(psth: Psth, trigger, win, *, grp=None, plot_type: str = "bar", remap=None,
                    func=None, ax=None):
    """Port of psth2tuningfunc.m: per-trial response in `win` -> tuning plot.

    Each trial's rate is `func` (default nanmean) over psth.rate_rsp in
    `win[0] <= x < win[1]`; grp (default psth.grp) is optionally remapped
    with `remap` = [[old...], [new...]] and the rates are drawn with
    plot_xyerr ('line') or plot_bargrp ('bar').

    MATLAB declares outputs [hP mean_rate trial_rate] but only ever sets hP
    (for 'line'), and ignores `sTrigger` and `bTrialData`. Here `trigger`
    is likewise unused; the function returns (plot result, per-trial
    rates, grp after remap) so the numbers are usable.
    """
    from libpopulation.plotting import plot_bargrp
    from libpopulation.xy_plots import plot_xyerr
    from libutil.remap_array import remap_array

    grp = np.asarray(psth.grp if grp is None else grp, dtype=float).ravel()
    x = np.asarray(psth.x).ravel()
    b_toi = (x >= win[0]) & (x < win[1])
    rr = np.atleast_2d(psth.rate_rsp)[:, b_toi]
    with np.errstate(all="ignore"), warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        rates = np.nanmean(rr, axis=1) if func is None else func(rr, axis=1)
    if remap is not None:
        remap = np.asarray(remap, dtype=float)
        grp = remap_array(grp, remap[0], remap[1])
    if plot_type == "line":
        h = plot_xyerr(grp, rates, ax=ax)
    elif plot_type == "bar":
        h = plot_bargrp(rates, grp, ax=ax)
    else:
        raise ValueError(f"Unknown plot_type: {plot_type}")
    return h, rates, grp


def psths2array(psths: dict, varname: str, dataname, trigger=0, win=(-np.inf, np.inf)):
    """Port of psths2array.m: serialise one field of many psths into rows.

    For each name in `dataname`, the field `varname` ([n_grp, n_time]) is
    cut per group to `win` around `trigger` and the groups are joined into
    one row. Rows are stacked and time bins with any NaN are dropped.
    Returns (comb_rsp [n_name, n_bin], borders [n_grp] cumulative lengths).

    MATLAB quirks kept: the windows come from psth2time on the *last*
    psth in `dataname` and apply to all of them; with trigger 0 and an
    infinite window edge, the edge becomes the shared x range (largest
    start / smallest end); `borders` are from the last psth and count
    bins before the NaN-column removal. Not ported: the two debug
    `imagesc` panels MATLAB draws; MATLAB's mismatched-length error
    message itself errors (undefined `len`/`nSerLen`), here it is a
    ValueError.
    """
    names = list(np.atleast_1d(dataname))
    win = np.asarray(win, dtype=float)
    mm = np.array([[np.min(psths[n].x), np.max(psths[n].x)] for n in names])
    _, win_out = psth2time(psths[names[-1]], trigger, win)
    is_zero = not isinstance(trigger, str) and np.size(trigger) == 1 and float(trigger) == 0
    if is_zero and np.isinf(win[0]):
        win_out[:, 0] = mm[:, 0].max()
    if is_zero and np.isinf(win[1]):
        win_out[:, 1] = mm[:, 1].min()

    rows, n_len, borders = [], None, None
    for n in names:
        p = psths[n]
        x = np.asarray(p.x).ravel()
        val = np.atleast_2d(getattr(p, varname))
        n_g = np.atleast_2d(p.mean).shape[0]
        parts, borders, tot = [], np.zeros(n_g, dtype=int), 0
        for i_g in range(n_g):
            seg = val[i_g, (x >= win_out[i_g, 0]) & (x < win_out[i_g, 1])]
            parts.append(seg)
            tot += seg.size
            borders[i_g] = tot
        row = np.concatenate(parts)
        if n_len is None:
            n_len = row.size
        elif n_len != row.size:
            raise ValueError(f"serialized length ({row.size}) of {n} is different from other ({n_len})")
        rows.append(row)
    comb = np.vstack(rows).astype(float)
    comb = comb[:, ~np.isnan(comb).any(axis=0)]
    return comb, borders


def psths2rocarray(psths: dict, fn=None, plot: bool = False):
    """Port of psths2rocarray.m (function named psth2rocarray): stack each
    psth's `roc_val` [n_cond, n_time] (cropped to the shortest n_time, then
    flattened condition after condition, as MATLAB's `tmp(:)'` of the transpose does) into one
    row per psth, and drop columns that contain any NaN. `roc_val` is read as
    an attribute or dict key. With plot=True shows MATLAB's two imagesc panels
    (before/after dropping NaN columns)."""
    fn = list(psths) if fn is None else list(fn)
    get = lambda p: np.atleast_2d(np.asarray(p["roc_val"] if isinstance(p, dict) else p.roc_val, dtype=float))
    n_len = min(get(psths[f]).shape[1] for f in fn)
    rows = [get(psths[f])[:, :n_len].ravel() for f in fn]  # MATLAB tmp(:)' of tmp = roc(:,1:n)' = rows of roc, joined
    comb = np.vstack(rows)
    full = comb
    comb = comb[:, ~np.any(np.isnan(comb), axis=0)]
    if plot:
        import matplotlib.pyplot as plt

        fig, axs = plt.subplots(2, 2)
        axs[0, 0].imshow(full, aspect="auto", interpolation="nearest")
        axs[1, 0].imshow(comb, aspect="auto", interpolation="nearest")
    return comb
