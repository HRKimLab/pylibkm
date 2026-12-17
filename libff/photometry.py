"""Ports of libkm/libff: preprocess_photometry.m, get_photometry_baseline.m,
get_photometry_baseline_simple.m (and libutil/nanzscore.m, which they use).

Indices in MATLAB are 1-based sample numbers (1 sample = 1 ms at 1 kHz);
the loops below keep MATLAB's 1-based counters and subtract 1 only when
indexing numpy arrays, so the sample grids match MATLAB exactly.
"""
from __future__ import annotations

import numpy as np
import scipy.signal


def _prctile(v, p):
    """MATLAB prctile: ignores NaN, 'hazen' interpolation; NaN if all NaN."""
    v = np.asarray(v, dtype=float)
    v = v[~np.isnan(v)]
    if v.size == 0:
        return np.nan
    return float(np.percentile(v, p, method="hazen"))


def nanzscore(x):
    """Port of libutil/nanzscore.m for a vector: (x - nanmean) / nanstd (N-1);
    a zero std is replaced by 1."""
    x = np.asarray(x, dtype=float)
    mu = np.nanmean(x)
    sd = np.nanstd(x, ddof=1)
    if sd == 0:
        sd = 1.0
    return (x - mu) / sd


def _base_from_windows(raw_iti, raw, winlen, pct_crit):
    """The part shared by both baseline functions (lines 11-27 of the simple one)."""
    n = raw_iti.size
    fp_base = np.full(n, np.nan)
    subsample_int = 100
    half = winlen // 2
    for ii in range(1, n - half + 1, 250):  # MATLAB 1:250:length-(winlen/2)
        start_idx = max(ii - half, 1)
        end_idx = ii + half
        fp_base[ii - 1] = _prctile(raw_iti[start_idx - 1:end_idx:subsample_int], pct_crit)
    # first winlen has the biggest drop: use increasing windows from the left
    m = min(winlen, n)
    fp_base[:m] = np.nan
    for ii in range(1000, m + 1, 1000):
        start_idx = max(1, ii - 6000)
        end_idx = ii + 2000 + ii / 5
        stop = int(np.floor(min(end_idx, raw.size)))
        fp_base[ii - 1] = _prctile(raw[start_idx - 1:stop:10], pct_crit)
    return fp_base


def get_photometry_baseline_simple(raw, winlen: int, pct_crit: float = 10, debug: bool = False):
    """Port of get_photometry_baseline_simple.m.

    Baseline = the `pct_crit` percentile of `raw` in a moving `winlen`-sample
    window (sampled every 100 samples, evaluated every 250 samples), with
    growing windows over the first `winlen` samples, then linearly
    interpolated to every sample. Returns (sm_base, fp_base): the
    interpolated baseline and the sparse, un-interpolated one. `debug` is
    accepted and unused, as in MATLAB.
    """
    raw = np.asarray(raw, dtype=float).ravel()
    fp_base = _base_from_windows(raw.copy(), raw, winlen, pct_crit)
    t = np.arange(1, raw.size + 1, dtype=float)
    bv = ~np.isnan(fp_base)
    sm_base = _interp1_linear(t[bv], fp_base[bv], t)
    return sm_base, fp_base


def _interp1_linear(xp, fp, x):
    """MATLAB interp1(..., 'linear'): NaN outside [xp(1), xp(end)]."""
    out = np.interp(x, xp, fp)
    out[(x < xp[0]) | (x > xp[-1])] = np.nan
    return out


def get_photometry_baseline(raw, winlen: int, pct_crit: float = 10, debug: bool = False, *,
                            trial_on, trial_off, unexp_rew_on, motor_time, ignore_trials: bool = True):
    """Port of get_photometry_baseline.m.

    MATLAB reads the trial times from the globals `data.tr` / `data.motor_time`
    and the protocol from `data.one_time_params.Protocol` (+ `gC`); here they
    are explicit arguments:
      trial_on, trial_off, unexp_rew_on -- `data.tr.TrialOn/TrialOff/UnexpRewOn`
        (1-based sample numbers, NaN = none);
      motor_time -- `data.motor_time`;
      ignore_trials -- False for the VR_FREEMOVE_WO_REW protocol, where MATLAB
        does not blank trial periods (True for every other protocol).
    Samples from each TrialOn to TrialOff+2 s, and from each unexpected
    reward to +5 s, are left out of the baseline; so is everything after the
    last valid trial's TrialOff.
    The `debug` figure is not ported (raises NotImplementedError).
    """
    if debug:
        raise NotImplementedError("get_photometry_baseline: debug plot is not ported")
    if winlen % 2 != 0:
        raise AssertionError("winlen should be even")
    raw = np.asarray(raw, dtype=float).ravel()
    n = raw.size
    trial_on = np.asarray(trial_on, dtype=float).ravel()
    trial_off = np.asarray(trial_off, dtype=float).ravel()
    unexp = np.asarray(unexp_rew_on, dtype=float).ravel()
    motor_time = np.asarray(motor_time, dtype=float).ravel()

    raw_iti = raw.copy()
    valid = np.flatnonzero(~np.isnan(trial_on))
    if ignore_trials:
        for i_t in valid:
            a, b = int(trial_on[i_t]), int(min(trial_off[i_t] + 2000, n))
            raw_iti[a - 1:b] = np.nan
        for u in unexp[~np.isnan(unexp)]:
            a, b = int(u), int(min(u + 5000, n))
            raw_iti[a - 1:b] = np.nan
    last_off = int(trial_off[valid[-1]])
    raw_iti[last_off - 1:] = np.nan

    fp_base = _base_from_windows(raw_iti, raw, winlen, pct_crit)
    i_first = int(np.flatnonzero(~np.isnan(fp_base))[0])
    fp_base[:i_first + 1] = fp_base[i_first]
    i_last = int(np.flatnonzero(~np.isnan(fp_base))[-1])
    fp_base[last_off:] = fp_base[i_last]
    bv = ~np.isnan(fp_base)
    m = motor_time.size
    bvm = bv[:m]
    sm_base = _interp1_linear(motor_time[bvm], fp_base[:m][bvm], motor_time)
    return sm_base, fp_base


# 2nd-order 60 Hz notch, Q=10, Fs=1 kHz: identical to MATLAB's
# design(fdesign.notch('N,F0,Q', 2, 60, 10, 1000)) (checked to 1e-11)
def _notch(fs):
    return scipy.signal.iirnotch(60.0, 10.0, fs)


def preprocess_photometry(raw_g, raw_r=None, *, debug: bool = False, pct_base: float = 10, fs: float = 1000,
                          return_internals: bool = False):
    """Port of preprocess_photometry.m. `raw_g`/`raw_r` are 1 kHz voltage
    traces ([n] or [1, n]); `raw_r` defaults to zeros.

    Returns oG [6, n]:
      0 zscored green after drift correction, 1 same for red,
      2 raw green, 3 raw red,
      4 zscored residual of green after regressing out red (+ constant + linear trend),
      5 raw residual.
    As in MATLAB, rows 0-1 subtract the baseline (found on the 60 Hz-filtered
    signal) from the *unfiltered* raw signal, and rows 2-3 hold the
    unfiltered signal although MATLAB's comment calls them "filtered".
    `debug=True` draws MATLAB's 6-panel figure (returned with oG).
    With `return_internals=True` a dict of the intermediate signals is
    returned as well.
    """
    raw_g = np.asarray(raw_g, dtype=float)
    if raw_g.ndim == 2:
        if raw_g.shape[0] != 1:
            raise AssertionError("rawG should be row vector [1, # sample]")
        raw_g = raw_g[0]
    raw_r = np.zeros_like(raw_g) if raw_r is None or np.size(raw_r) == 0 else np.asarray(raw_r, dtype=float)
    if raw_r.ndim == 2:
        if raw_r.shape[0] != 1:
            raise AssertionError("rawR should be row vector [1, # sample]")
        raw_r = raw_r[0]
    if raw_r.size != raw_g.size:
        raise AssertionError("length of rawR and rawG should be same.")

    b, a = _notch(fs)
    v_g = scipy.signal.lfilter(b, a, raw_g)
    v_r = scipy.signal.lfilter(b, a, raw_r)

    base_g, _ = get_photometry_baseline_simple(v_g, 120000, pct_base)
    base_r, _ = get_photometry_baseline_simple(v_r, 120000, pct_base)

    n = raw_g.size
    o_g = np.empty((6, n))
    o_g[0] = nanzscore(raw_g - base_g)
    o_g[1] = nanzscore(raw_r - base_r)
    o_g[2] = raw_g
    o_g[3] = raw_r

    t = np.arange(1, n + 1, dtype=float)
    design = np.column_stack([v_r, np.ones(n), t])
    # MATLAB regress = least squares (QR); lstsq gives the same solution
    coef, *_ = np.linalg.lstsq(design, v_g, rcond=None)
    fit_base_g = design @ coef
    res_g = v_g - fit_base_g
    o_g[4] = nanzscore(res_g)
    o_g[5] = res_g

    internals = dict(v_g=v_g, v_r=v_r, base_g=base_g, base_r=base_r, fit_base_g=fit_base_g, b=coef)
    fig = _debug_figure(o_g, internals, fs) if debug else None
    out = (o_g,)
    if debug:
        out += (fig,)
    if return_internals:
        out += (internals,)
    return out[0] if len(out) == 1 else out


def _debug_figure(o_g, d, fs):
    import matplotlib.pyplot as plt

    v_g, v_r = d["v_g"], d["v_r"]
    i = np.arange(0, v_g.size, 10)
    t = np.arange(1, v_g.size + 1) / fs
    fig, axs = plt.subplots(6, 1, sharex=True, figsize=(8, 10))
    axs[0].plot(t[i], v_g[i], color=(0, 1, 0), label="Raw")
    axs[0].plot(t[i], d["base_g"][i], color=(0, .3, 0), label="Base")
    axs[0].set(ylabel="Signal (V)", title="Green raw signal and baseline"); axs[0].legend()
    axs[1].plot(t[i], o_g[0, i], color=(0, 1, 0))
    axs[1].set(ylabel="Signal (zscore)", title="Green, zscored signal")
    axs[2].plot(t[i], v_r[i], color=(1, 0, 0), label="Raw")
    axs[2].plot(t[i], d["base_r"][i], color=(.3, 0, 0), label="Base")
    axs[2].set(ylabel="Signal (V)", title="Red raw signal and baseline"); axs[2].legend()
    axs[3].plot(t[i], o_g[1, i], color=(1, 0, 0))
    axs[3].set(ylabel="Signal (zscore)", title="Red, zscored signal")
    axs[4].plot(t[i], v_g[i], color=(0, 1, 0), label="Raw")
    axs[4].plot(t[i], d["fit_base_g"][i], color=(0, .3, 0), label="Fitted base")
    axs[4].set(ylabel="Signal (V)", title="Green raw signal and Red fitted to Green for baseline"); axs[4].legend()
    axs[5].plot(t[i], o_g[4, i], color=(0, 1, 0))
    axs[5].set(ylabel="Signal (zscore)", xlabel="Time", title="Green, residual from the above is zscored")
    fig.tight_layout()
    return fig
