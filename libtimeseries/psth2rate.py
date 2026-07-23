# Port of libkm/libtimeseries/psth2time.m, psth2rate.m, mpsths2rate.m --
# rate/response quantification from already-computed Psth structs (as
# opposed to rate.py's compute_rate*, which computes psths from raw
# spike/behavior streams). First real caller in this port:
# protocol_specific/DARamping/pop_DA_Uncertainty.py.
from __future__ import annotations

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


def psth2rate(psth: Psth, trigger, win: np.ndarray, func=None) -> np.ndarray:
    """Port of psth2rate.m's default (`otherwise`) branch only -- the
    string-keyword `func` special cases ('peaktime'/'peak'/'dy'/'sum')
    aren't exercised by any real caller in this port, so they're not
    implemented (matches this project's "port what's real" precedent).
    Returns mean_rate, shape [n_grp]."""
    if func is None:
        func = lambda x: np.nanmean(x)  # noqa: E731 -- matches MATLAB's @(x) nanmean(x,2) default

    n_grp = psth.mean.shape[0]
    _trig, win_expanded = psth2time(psth, trigger, win)

    mean_rate = np.full(n_grp, np.nan)
    x = psth.x
    for i_g in range(n_grp):
        lo, hi = win_expanded[i_g]
        if np.isnan(lo) or np.isnan(hi):
            continue
        b_v = (x >= lo) & (x < hi)
        b_vn = psth.numel[i_g, :] > (psth.n_grp[i_g] / 3)
        b_v = b_v & b_vn
        if not np.any(b_v):
            continue
        mean_rate[i_g] = func(psth.mean[i_g, b_v])
    return mean_rate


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
