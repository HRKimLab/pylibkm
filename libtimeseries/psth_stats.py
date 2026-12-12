"""Ports of test_psth.m and its ROC helpers (km_export rocN.m,
ROC_signif_test.m).

The module is not called test_psth.py so pytest does not collect it.
"""
import numpy as np


def roc_n(x, y, n=100):
    """Port of rocN.m: area under the ROC curve of x vs y using n thresholds.

    > 0.5 means x tends to be larger than y. Returns NaN if either is empty.
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if x.size == 0 or y.size == 0:
        return np.nan
    z = np.linspace(min(x.min(), y.min()), max(x.max(), y.max()), n)
    fa = np.array([np.sum(y > zi) for zi in z])[::-1] / y.size
    hit = np.array([np.sum(x > zi) for zi in z])[::-1] / x.size
    fa[0] = hit[0] = 0
    fa[-1] = hit[-1] = 1
    return float(np.trapezoid(hit, fa) if hasattr(np, "trapezoid") else np.trapz(hit, fa))


def roc_signif_test(dist1, dist2, n_iter=2000, rng=None):
    """Port of ROC_signif_test.m: ROC area plus a permutation p-value.

    p = fraction of n_iter label shuffles whose |ROC - 0.5| exceeds the
    observed one. Returns (roc, p, low_ci, hi_ci); the CI indices follow
    MATLAB exactly (`floor(alpha/2*N)`, `ceil((1-alpha)/2*N)`, 1-based),
    so hi_ci is really the median of the shuffled ROCs, as in MATLAB.
    The shuffles use numpy's RNG, so p and the CI differ from MATLAB's run
    to run; the ROC value itself is deterministic and matches.
    """
    d1 = np.asarray(dist1, dtype=float).ravel()
    d2 = np.asarray(dist2, dtype=float).ravel()
    if d1.size == 0 or d2.size == 0:
        return np.nan, np.nan, np.nan, np.nan
    rng = np.random.default_rng(rng)
    roc = roc_n(d1, d2, 100)
    alld = np.concatenate([d1, d2])
    test = np.empty(n_iter)
    for i in range(n_iter):
        perm = alld[rng.permutation(alld.size)]
        test[i] = roc_n(perm[:d1.size], perm[d1.size:], 100)
    count = np.sum(np.abs(roc - 0.5) < np.abs(test - 0.5))
    test.sort()
    alpha = 0.05
    low = test[int(np.floor(alpha / 2 * n_iter)) - 1]
    hi = test[int(np.ceil((1 - alpha) / 2 * n_iter)) - 1]
    return roc, count / n_iter, low, hi


def test_psth(psth, time_window, method, grp=None, ax=None, rng=None):
    """Port of libtimeseries/test_psth.m.

    time_window = [base_lo, base_hi, resp_lo, resp_hi] (s).
    method:
      'peak_time' -> (peak value [n_grp], peak time [n_grp]) of psth.mean
          in the response window; with `ax` (gid 'psth'), marks the peaks.
      'roc' -> (ROC of per-trial response vs baseline mean, permutation p)
          over trials with psth.grp == grp (all trials if grp is None).
      'dprime' -> (d', NaN) for a 1-group psth.

    Kept from MATLAB on purpose (open item for HRK): 'peak_time' reports
    `x(idx_win_start + p)` with p the 1-based argmax, i.e. one bin *after*
    the actual peak, and errors if the peak is the window's last sample
    of the psth. Fixing it would change numbers from existing analyses.
    """
    import warnings

    if psth is None:
        return np.nan, np.nan
    x = np.asarray(psth.x).ravel()
    tw = np.asarray(time_window, dtype=float)
    b_base = (x >= tw[0]) & (x < tw[1])
    b_resp = (x >= tw[2]) & (x < tw[3])
    mean = np.atleast_2d(psth.mean)

    if method == "peak_time":
        idx_start = int(np.flatnonzero(x >= tw[2])[0])  # 0-based
        n_g = mean.shape[0]
        v, p = np.full(n_g, np.nan), np.full(n_g, np.nan)
        for g in range(n_g):
            seg = mean[g, b_resp]
            # MATLAB max ignores NaN unless all are NaN (then index 1, value NaN)
            if np.all(np.isnan(seg)):
                i_max = 0
            else:
                i_max = int(np.nanargmax(seg))
            v[g] = seg[i_max]
            # MATLAB: p = x(idx_win_start + p_1based) -> 0-based idx_start + i_max + 1
            p[g] = x[idx_start + i_max + 1]
        if ax is not None:
            if isinstance(ax, (list, tuple, np.ndarray)) and len(ax) == 2:
                ax = ax[1]
            if ax.get_gid() != "psth":
                raise ValueError("ax must be the psth axis (gid 'psth')")
            (h,) = ax.plot(p, v, linestyle="none", marker="v", markersize=5)
            h.set_gid("peak")
        return v, p

    grp_all = np.asarray(psth.grp, dtype=float).ravel()
    b_v = np.ones(grp_all.size, dtype=bool) if grp is None else grp_all == grp
    rr = np.atleast_2d(psth.rate_rsp)[b_v]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)
        r_b = np.nanmean(rr[:, b_base], axis=1)
        r_r = np.nanmean(rr[:, b_resp], axis=1)

    if method == "roc":
        roc, p, _, _ = roc_signif_test(r_r, r_b, rng=rng)
        return roc, p
    if method == "dprime":
        if mean.shape[0] != 1:
            raise ValueError("dprime needs a 1-group psth")
        std = np.atleast_2d(psth.std)[0]
        sig1, sig2 = std[b_base].mean(), std[b_resp].mean()
        m1, m2 = mean[0, b_base].mean(), mean[0, b_resp].mean()
        return (m2 - m1) / np.sqrt((sig1 ** 2 + sig2 ** 2) / 2), np.nan
    raise ValueError(f"Unknown method: {method}")
