"""In-memory PSTH-struct manipulation (libtimeseries' "PSTH struct
management" category): ports of `modify_psth.m`, `nullify_psth.m`,
`refine_psth.m`, `realign_psth.m`, `sample_trials_psth.m`, plus their
helpers `find_closest.m` (libutil) and `array2array_fixwin.m`
(km_internal/analysis_general).

MATLAB iterates over a psth struct's fields with `fieldnames` and decides
what to do with each field purely from its *shape*: a field whose column
count equals the time length `nLen` is a time series, and one whose row
count equals the group count `nG` is per-group. `Psth` here is a
dataclass, so the same loop runs over `dataclasses.fields(psth)`. The one
thing a Python array loses is MATLAB's row-vs-column orientation of a 1D
vector, so `_as_matlab_2d` restores it: `x` is a MATLAB row vector
`[1, nLen]`, and every other 1D field (`gname`, `gnumel`, `n_grp`, `grp`,
`grpid`, `idx_sorted_by_num`, ...) is a MATLAB column vector. Non-array
fields (`event`, `ginfo`, `n_color`, `win_len`, ...) are never time series
and are copied unchanged, matching MATLAB's `size(field, 2) ~= nLen` copy
branch.
"""
from __future__ import annotations

import copy
import dataclasses
import warnings

import numpy as np

from .avggrp import Psth, compute_avggrp
from .psth2rate import psth2time

__all__ = [
    "find_closest",
    "array2array_fixwin",
    "modify_psth",
    "nullify_psth",
    "refine_psth",
    "realign_psth",
    "sample_trials_psth",
]


# ----------------------------------------------------------------- helpers
def _as_matlab_2d(name: str, val):
    """Return `val` as a 2D array in MATLAB orientation, or None if `val`
    isn't a numeric/array field. 1D `x` -> row; any other 1D -> column."""
    if val is None or isinstance(val, (dict, str)) or np.isscalar(val):
        return None
    if not isinstance(val, np.ndarray):
        return None
    if val.ndim == 1:
        return val[None, :] if name == "x" else val[:, None]
    if val.ndim == 2:
        return val
    return None


def _restore_shape(orig, arr2d: np.ndarray):
    """Undo `_as_matlab_2d`: give back a 1D array if the original was 1D."""
    if isinstance(orig, np.ndarray) and orig.ndim == 1:
        return arr2d.reshape(-1)
    return arr2d


def _array_fields(psth):
    return [f.name for f in dataclasses.fields(psth)]


def find_closest(find_these, in_this_array, crit: float = np.inf):
    """Port of libutil/find_closest.m (closest-match `ismember`).

    Returns `(idx, b_match)`: 0-based indices into `in_this_array` (NaN where
    there's no match within `crit`) and a boolean match mask. Ties go to the
    first (lowest-index) element, like MATLAB's `min`.
    """
    find_these = np.atleast_1d(np.asarray(find_these, dtype=float))
    target = np.asarray(in_this_array, dtype=float).reshape(-1)
    idx = np.full(find_these.shape, np.nan)
    b_match = np.zeros(find_these.shape, dtype=bool)
    for i, v in enumerate(find_these.flat):
        d = np.abs(target - v)
        if np.all(np.isnan(d)):
            continue
        j = int(np.nanargmin(d))
        if d[j] <= crit:
            idx.flat[i] = j
            b_match.flat[i] = True
    return idx, b_match


def array2array_fixwin(ar_data: np.ndarray, t_event) -> tuple[np.ndarray, np.ndarray]:
    """Port of km_internal/analysis_general/array2array_fixwin.m.

    Re-aligns each row of `ar_data` ([nRow, nLen]) so that column
    `t_event[i]` moves to a fixed pivot, in an output of width
    `2*nLen + 1`. `t_event` is **0-based** here (MATLAB's is 1-based).

    Exact MATLAB placement is kept, including its offset: MATLAB writes row
    `i` to columns `off:off+nLen-1` with `off = nLen - tEvent` (1-based), so
    the event sample lands at 1-based column `nLen - 1`, i.e. two columns
    left of the centre of `t = -nLen:nLen`. `realign_psth` inherits this,
    so a realigned trigger sits at x = -2 bins, not 0. Kept for parity
    with MATLAB results rather than "fixed".
    """
    ar_data = np.asarray(ar_data, dtype=float)
    n_t, n_len = ar_data.shape
    ar = np.full((n_t, 2 * n_len + 1), np.nan)
    t = np.arange(-n_len, n_len + 1)
    t_event = np.atleast_1d(np.asarray(t_event, dtype=float))
    for i in range(n_t):
        if np.isnan(t_event[i]):
            continue
        te1 = int(t_event[i]) + 1  # MATLAB 1-based index
        if not te1 < n_len:
            raise AssertionError("tEvent values should be less than size(arData,2)")
        off = n_len - te1  # 1-based start column
        ar[i, off - 1:off - 1 + n_len] = ar_data[i, :]
    return ar, t


def _matlab_colon(a: float, step: float, b: float) -> np.ndarray:
    """MATLAB's `a:step:b` (count includes b when it's reached up to fp noise)."""
    n = int(np.floor((b - a) / step + 1e-10)) + 1
    return a + step * np.arange(n)


# ------------------------------------------------------------- modify_psth
_MODIFY_OPS = {
    "nullify", "trimright", "cropleft", "cropright", "homogenize", "subtract_mean",
    "subtract_argmax_gnumel", "subtract_baseline", "assignleft", "shift2right",
    "cumsum", "adjust_x",
}


def modify_psth(psth, op: str, trigger=0.0, win=(0.0, 0.0), p1=None):
    """Port of modify_psth.m: apply operation `op` to every time-series field.

    `psth` may be a `Psth`, a `dict[str, Psth]` (MATLAB's struct of psths --
    each is modified in turn), a list (MATLAB cell), or None (MATLAB's empty
    `double` -> returns None). `trigger`/`win` (seconds) are expanded per
    group by `psth2time` into an absolute `[nG, 2]` window `sWin`; `p1` is
    the operation's extra parameter.

    Operations (all MATLAB ones):
    - `nullify`: NaN inside `sWin` for per-group time series.
    - `trimright`: drop time points with `x >= max(x) - p1` (x included).
    - `cropleft`: cut the `sWin` segment out and shift the rest left,
      NaN-padding the end.
    - `cropright`: **not ported** -- see the NotImplementedError message.
    - `homogenize`: inside `sWin`, copy group `p1`'s (1-based) values.
    - `subtract_mean`: subtract each group's mean from its `rate_rsp`
      trials and recompute the psth with `compute_avggrp` (default args,
      exactly as MATLAB does -- the result is a brand-new psth).
    - `subtract_argmax_gnumel`: subtract the most-populated group's `mean`.
    - `subtract_baseline`: subtract each group's `nanmean` of `mean` in `sWin`.
    - `assignleft`: inside `sWin`, hold the window's first value.
    - `shift2right`: shift the `sWin` segment right by its own duration and
      fill the original segment with its first value.
    - `cumsum`: cumulative sum of `mean` along time.
    - `adjust_x`: reindex every time series onto new x `p1` (exact
      matches; NaN where `p1` has no match). `adjust_psth_range`'s
      `adjust_anyway` path uses its own seconds-safe version of this.

    `pDiff` becomes all-NaN for every op except `adjust_x`/`trimright`, as in
    MATLAB.
    """
    if op not in _MODIFY_OPS:
        raise ValueError(f"Unknown operation: {op}")
    if psth is None:
        return None
    if isinstance(psth, dict):
        return {k: modify_psth(v, op, trigger, win, p1) for k, v in psth.items()}
    if isinstance(psth, (list, tuple)):
        return [modify_psth(v, op, trigger, win, p1) for v in psth]
    if not isinstance(psth, Psth):
        raise TypeError(f"Unknown psth type: {type(psth).__name__}")

    mean = np.atleast_2d(psth.mean)
    if mean.size == 0:
        return psth
    n_g, n_len = mean.shape
    x = np.asarray(psth.x, dtype=float).reshape(-1)
    _, s_win = psth2time(psth, trigger, np.asarray(win, dtype=float))

    if op == "cropright":
        raise NotImplementedError(
            "modify_psth 'cropright' is not ported: the MATLAB code assigns iVT-1 values "
            "into iVT slots (ret(iG,(nVT+1):(iVT+nVT)) = ret(iG,1:(iVT-1))), so it errors "
            "with a dimension mismatch in real MATLAB except when iVT==2, and no real "
            "caller uses it."
        )

    if op == "subtract_mean":
        rate_rsp = np.array(psth.rate_rsp, dtype=float, copy=True)
        grp = np.asarray(psth.grp, dtype=float).reshape(-1)
        for i_g in range(1, n_g + 1):
            b = grp == i_g
            rate_rsp[b, :] = rate_rsp[b, :] - mean[i_g - 1, :]
        return compute_avggrp(psth.x, rate_rsp, psth.grp)

    ret = copy.deepcopy(psth)
    done = set()
    if op not in ("adjust_x", "trimright"):
        done.add("x")
        if psth.pDiff is not None:
            ret.pDiff = np.full(np.shape(psth.pDiff), np.nan)
        done.add("pDiff")

    if op == "trimright":
        b_vx = x < np.max(x) - p1
    if op == "adjust_x":
        new_x = np.asarray(p1, dtype=float).reshape(-1)
        pos = {v: i for i, v in reversed(list(enumerate(x)))}  # first match, like ismember
        i_psth = np.array([pos.get(v, -1) for v in new_x])
        b_new = i_psth >= 0
    if op == "subtract_argmax_gnumel":
        i_max_grp = int(np.argmax(np.asarray(psth.gnumel).reshape(-1)))

    def bvt(i_g):
        return (s_win[i_g, 0] <= x) & (x < s_win[i_g, 1])

    for fn in _array_fields(psth):
        if fn in done:
            continue
        orig = getattr(psth, fn)
        a = _as_matlab_2d(fn, orig)
        if a is None or a.shape[1] != n_len:
            continue  # not a time series: copied as-is (deepcopy above)
        a = np.array(a, dtype=float, copy=True)
        per_grp = a.shape[0] == n_g

        if op == "nullify":
            if per_grp:
                for i_g in range(n_g):
                    a[i_g, bvt(i_g)] = np.nan
        elif op == "trimright":
            a = a[:, b_vx]
        elif op == "cropleft":
            if per_grp:
                for i_g in range(n_g):
                    b = bvt(i_g)
                    if not b.any():
                        continue
                    i0 = int(np.flatnonzero(b)[0])  # 0-based iVT-1
                    n_vt = int(b.sum())
                    n_rest = n_len - (i0 + 1) - n_vt
                    if n_rest >= 0:
                        a[i_g, i0:i0 + n_rest + 1] = a[i_g, i0 + n_vt:i0 + n_vt + n_rest + 1].copy()
                    start = i0 + n_rest  # 0-based (iVT+nRest)-1
                    if start < 0:
                        raise IndexError("modify_psth cropleft: index 0 (MATLAB would error here)")
                    a[i_g, start:] = np.nan
        elif op == "homogenize":
            if not (1 <= p1 <= n_g):
                raise AssertionError(f"p1 should be between 1 - {n_g}")
            if per_grp:
                for i_g in range(n_g):
                    b = bvt(i_g)
                    a[i_g, b] = a[int(p1) - 1, b]
        elif op == "subtract_argmax_gnumel":
            if per_grp and fn == "mean":
                a = a - a[i_max_grp, :]
        elif op == "subtract_baseline":
            if per_grp and fn == "mean":
                for i_g in range(n_g):
                    b = (x >= s_win[i_g, 0]) & (x < s_win[i_g, 1])
                    with warnings.catch_warnings():
                        warnings.simplefilter("ignore", RuntimeWarning)
                        a[i_g, :] = a[i_g, :] - np.nanmean(a[i_g, b])
        elif op == "assignleft":
            if per_grp:
                for i_g in range(n_g):
                    b = bvt(i_g)
                    if not b.any():
                        continue
                    a[i_g, b] = a[i_g, int(np.flatnonzero(b)[0])]
        elif op == "shift2right":
            if per_grp:
                for i_g in range(n_g):
                    b = bvt(i_g)
                    dur = s_win[i_g, 1] - s_win[i_g, 0]
                    b_targ = (s_win[i_g, 0] + dur <= x) & (x < s_win[i_g, 1] + dur)
                    if not b.any():
                        continue
                    n_vt = int(b.sum())
                    i_left = int(np.flatnonzero(b)[0])
                    i_tleft = int(np.flatnonzero(b_targ)[0])
                    # MATLAB compares 1-based iTLeft + nVT <= length(bVT)
                    if (i_tleft + 1) + n_vt <= n_len:
                        n_copy = n_vt
                    else:
                        n_copy = n_len - (i_tleft + 1)
                        warnings.warn(f"shift2right: trim the shifted points, {n_vt} -> {n_copy}")
                    const_val = a[i_g, i_left]
                    a[i_g, i_tleft:i_tleft + n_copy] = a[i_g, i_left:i_left + n_copy].copy()
                    a[i_g, b] = const_val
        elif op == "cumsum":
            if fn == "mean":
                a = np.cumsum(a, axis=1)
        elif op == "adjust_x":
            if fn == "x":
                setattr(ret, "x", new_x.copy())
                continue
            out = np.full((a.shape[0], new_x.size), np.nan)
            out[:, b_new] = a[:, i_psth[b_new]]
            a = out
        setattr(ret, fn, _restore_shape(orig, a))
    return ret


# ------------------------------------------------------ nullify/refine_psth
_NULLIFY_KEEP = {"x", "numel", "gname", "grp", "idx_sorted_by_num", "gnumel", "n_grp"}
# Python-only conveniences (not in MATLAB's struct) -- leave them alone too.
_PY_ONLY = {"cmap", "n_color"}


def nullify_psth(psth: Psth | None, b_vt=None, n_grp=None):
    """Port of nullify_psth.m: same-shaped psth whose data fields are NaN.

    `b_vt` (bool, same length as `x`; default all True) picks which time
    points to NaN in time-series fields; every other data field becomes
    entirely NaN. Meta fields (`x`, `numel`, `gname`, `grp`,
    `idx_sorted_by_num`, `gnumel`, `n_grp`) are kept. `n_grp` is accepted
    for signature parity but, as in MATLAB, unused.
    """
    if psth is None:
        warnings.warn("nullify_psth: psth is empty")
        return psth
    if not isinstance(psth, Psth):
        raise AssertionError("psth should be struct")
    x = np.asarray(psth.x).reshape(-1)
    b_vt = np.ones(x.shape, dtype=bool) if b_vt is None else np.asarray(b_vt, dtype=bool).reshape(-1)
    if b_vt.shape != x.shape:
        raise AssertionError("bVT should be the same size as x")
    ret = copy.deepcopy(psth)
    for fn in _array_fields(psth):
        if fn in _NULLIFY_KEEP or fn in _PY_ONLY:
            continue
        orig = getattr(psth, fn)
        a = _as_matlab_2d(fn, orig)
        if a is None:
            if isinstance(orig, (int, float, np.integer, np.floating)) and not isinstance(orig, bool):
                setattr(ret, fn, float("nan"))
            continue
        a = np.array(a, dtype=float, copy=True)
        if a.shape[1] == b_vt.size:
            a[:, b_vt] = np.nan
        else:
            a = np.full(a.shape, np.nan)
        setattr(ret, fn, _restore_shape(orig, a))
    return ret


def refine_psth(psth: Psth, refine_group: bool = False, refine_time: bool = False) -> Psth:
    """Port of refine_psth.m. `refine_group` drops groups whose `mean` is
    all-NaN from every per-group field. `refine_time` is a no-op, exactly as
    in MATLAB (its branch is an empty `% TODO`)."""
    mean = np.atleast_2d(psth.mean)
    n_g, n_len = mean.shape
    b_vg = ~np.all(np.isnan(mean), axis=1) if refine_group else np.ones(n_g, dtype=bool)
    ret = copy.deepcopy(psth)
    for fn in _array_fields(psth):
        orig = getattr(psth, fn)
        a = _as_matlab_2d(fn, orig)
        if a is None:
            continue
        if a.shape[0] == n_g:
            setattr(ret, fn, _restore_shape(orig, a[b_vg, :]))
    if refine_group and isinstance(ret.n_color, (int, np.integer)):
        ret.n_color = int(b_vg.sum())
    return ret


# ---------------------------------------------------------- realign_psth
def realign_psth(psth, trigger):
    """Port of realign_psth.m: re-centre every per-group time series on a
    per-group trigger time (seconds; scalar, per-group array, or an event
    name in `psth.event`).

    `psth` may be a `dict[str, Psth]` (each realigned). The new `x` is
    `(-dt*nLen):dt:(dt*nLen)` and every per-group series is shifted with
    `array2array_fixwin`, so -- exactly as in MATLAB -- the trigger lands at
    x = -2*dt rather than 0 (see `array2array_fixwin`). `pDiff` becomes NaN;
    `event` times are shifted by each group's trigger. Requires a time bin
    under 20 ms, like MATLAB.
    """
    if isinstance(psth, dict):
        return {k: realign_psth(v, trigger) for k, v in psth.items()}
    if not isinstance(psth, Psth):
        raise AssertionError("psth should be struct")
    trig, _ = psth2time(psth, trigger, np.array([0.0, 0.0]))
    mean = np.atleast_2d(psth.mean)
    if mean.size == 0:
        return psth
    n_g, n_len = mean.shape
    x = np.asarray(psth.x, dtype=float).reshape(-1)
    dt = x[1] - x[0]
    if not dt < 0.02:
        raise AssertionError(f"sTimeBin is too coarse ({dt:.3f}s) to perform re-aligning psth")
    i_trig, _ = find_closest(trig, x)

    ret = copy.deepcopy(psth)
    ret.x = _matlab_colon(-dt * n_len, dt, dt * n_len)
    if psth.event is not None:
        ret.event = {k: np.asarray(v, dtype=float) - trig for k, v in psth.event.items()}
    if psth.pDiff is not None:
        ret.pDiff = np.full(np.shape(psth.pDiff), np.nan)
    for fn in _array_fields(psth):
        if fn in ("x", "event", "pDiff"):
            continue
        orig = getattr(psth, fn)
        a = _as_matlab_2d(fn, orig)
        if a is None or a.shape[1] != n_len or a.shape[0] != n_g:
            continue
        realigned, _ = array2array_fixwin(a, i_trig)
        setattr(ret, fn, _restore_shape(orig, realigned))
    return ret


# ------------------------------------------------------ sample_trials_psth
def sample_trials_psth(psth: Psth, trials=None, xl=(-np.inf, np.inf), shuffled_pick: bool = False,
                       rng: np.random.Generator | None = None):
    """Port of sample_trials_psth.m: bootstrap-sample `rate_rsp` trials.

    `trials` is one count for all groups or one per group (default 1 each).
    For each group `gname[i]`, draws that many rows *with replacement* from
    the trials whose `grp == gname[i]` (or from all trials when
    `shuffled_pick`). Returns `(x, rsp, grp)` restricted to
    `xl[0] <= x <= xl[1]`. If `rate_rsp` is empty, returns `([], all-NaN
    rsp, all-NaN grp)` like MATLAB.

    Random draws come from `rng` (numpy), so individual samples can't match
    MATLAB's `randsample` stream -- only their distribution does.
    """
    rng = np.random.default_rng() if rng is None else rng
    n_grp_arr = np.asarray(psth.n_grp).reshape(-1)
    n_g = n_grp_arr.size
    trials = np.ones(n_g, dtype=int) if trials is None else np.atleast_1d(np.asarray(trials, dtype=int)).reshape(-1)
    if not (trials.size == 1 or trials.size == n_g):
        raise AssertionError("# of elements in trials should match # of groups in psth")
    if np.any(trials == 0):
        raise AssertionError("trials must be non-zero")
    if trials.size == 1 and n_g > 1:
        # MATLAB indexes trials(iG,1) for every group; with a scalar it would
        # error past group 1, so a scalar only works for a 1-group psth.
        raise IndexError("trials is a scalar but psth has more than one group (MATLAB errors here too)")

    x_all = np.asarray(psth.x, dtype=float).reshape(-1)
    b_vt = (xl[0] <= x_all) & (x_all <= xl[1])
    n_t = int(trials.sum())
    rsp = np.full((n_t, int(b_vt.sum())), np.nan)
    grp_out = np.full(n_t, np.nan)
    rate_rsp = np.asarray(psth.rate_rsp) if psth.rate_rsp is not None else np.empty((0, 0))
    if rate_rsp.size == 0:
        print("sample_trials_psth(): rate_rsp is empty")
        return np.array([]), rsp, grp_out

    x = x_all[b_vt]
    gname = np.asarray(psth.gname).reshape(-1)
    grp = np.asarray(psth.grp, dtype=float).reshape(-1)
    row = 0
    for i_g in range(n_g):
        n_tr = int(trials[i_g])
        grp_out[row:row + n_tr] = gname[i_g]
        pool = np.arange(grp.size) if shuffled_pick else np.flatnonzero(grp == gname[i_g])
        pick = rng.choice(pool, size=n_tr, replace=True)
        rsp[row:row + n_tr, :] = rate_rsp[np.ix_(pick, np.flatnonzero(b_vt))]
        row += n_tr
    assert row == n_t
    return x, rsp, grp_out
