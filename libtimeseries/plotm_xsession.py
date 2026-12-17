# Port of Z:\km_lab\libkm\libtimeseries\plotm_xsession.m (moved there from
# km_internal\analysis_general\ by HRK on 2026-12-17).
# First real caller: pybatchrun's protocol_specific/DARamping/pop_DASensor_ramping.py.
from __future__ import annotations

import numpy as np
from scipy import stats as sp_stats

from libpopulation.plotting import _p2s
from libpopulation.stats import signrank, ttest_1samp
from libpopulation.xy_plots import plot_xmyerr
from libtimeseries.colors import get_cmap


def plotm_xsession(
    mX: np.ndarray,
    *,
    color=None,
    ebtype: str = "bar",
    individual_style: str = "-",
    varname=None,
    estimator=None,
    idx_ref: int = 0,
    ax=None,
):
    """Port of plotm_xsession.m: plot time course of session data.
    mX: [subject, day, feature]. Returns (hPL, nVS, pDiff, pDiffRef, R, pR)
    matching the real function's [hPL nVS pDiff pDiffRef R pR] outputs.

    `idx_ref` is 0-based here (real MATLAB's `idx_ref=1`, the first
    session, 1-based). Deviation: MATLAB uses `idx_ref` only in its
    "any valid pair" guard and always tests against day 1
    (`ttest(mX(:,1,iL) - mX(:,iS,iL))`); here the test uses `idx_ref` as
    intended. With the default (day 1) both agree.

    `estimator` is a callable over axis 0 (default nanmean). Like MATLAB's
    `switch func2str(estimator)`, pDiffRef uses a paired t-test when its
    name is mean/nanmean (the default lambda counts as nanmean), signrank
    when it is median/nanmedian, and stays NaN for any other estimator.
    Deviation: MATLAB's median branch writes `[~, pDiffRef] = signrank(...)`,
    which stores signrank's 2nd output (h, 0/1), not the p-value (ttest's
    outputs are [h, p], so the mean branch is right). Here pDiffRef holds
    the signrank p-value in both branches; checked against MATLAB's own
    signrank p-values in tests/libtimeseries/test_plotm_xsession.py.
    """
    import matplotlib.pyplot as plt

    ax = ax or plt.gca()
    mX = np.asarray(mX, dtype=float)
    n_feature = mX.shape[2]
    n_day = mX.shape[1]
    session_id = np.arange(1, n_day + 1)
    if estimator is None:
        estimator = lambda a: np.nanmean(a, axis=0)  # noqa: E731
    est_name = getattr(estimator, "__name__", "")
    ref_test = "ttest" if est_name in ("<lambda>", "nanmean", "mean") else \
        "signrank" if est_name in ("nanmedian", "median") else None
    cmap = get_cmap(n_feature) if color is None else np.asarray(color, dtype=float)

    p_diff_ref = np.full((n_feature, n_day), np.nan)
    p_diff = np.full(n_feature, np.nan)
    r = np.full(n_feature, np.nan)
    p_r = np.full(n_feature, np.nan)
    n_vs = np.zeros((n_feature, n_day))
    h_pl = []

    for i_l in range(n_feature):
        plot_xmyerr(
            session_id, mX[:, :, i_l], color=cmap[i_l], errbar_type=ebtype,
            individual_style=individual_style, estimator=estimator, ax=ax,
        )
        # plot_xmyerr.m returns [~, hPL] (its line handles); this port's
        # plot_xmyerr instead returns (mean_y, sem_y) values, so grab the
        # mean line it just drew (its own `ax.plot(x, m_y, ...)` call)
        # directly off the axes for the legend below.
        h_pl.append(ax.lines[-1])

        n_vs[i_l, :] = np.sum(~np.isnan(mX[:, :, i_l]), axis=0)

        # anova1(mX(:,:,iL), [], 'off') -- one-way ANOVA, one group per day (column)
        cols = [mX[~np.isnan(mX[:, i_d, i_l]), i_d, i_l] for i_d in range(n_day)]
        cols = [c for c in cols if c.size > 0]
        if len(cols) >= 2:
            _, p_diff[i_l] = sp_stats.f_oneway(*cols)

        # corr(session_ids(:), tmp(:), 'type','Spearman', 'rows','pairwise')
        session_ids_full = np.tile(session_id, (mX.shape[0], 1))
        tmp = mX[:, :, i_l]
        b_v = ~np.isnan(tmp.ravel())
        if np.count_nonzero(b_v) >= 2:
            r[i_l], p_r[i_l] = sp_stats.spearmanr(session_ids_full.ravel()[b_v], tmp.ravel()[b_v])

        for i_s in range(n_day if ref_test else 0):
            diff = mX[:, idx_ref, i_l] - mX[:, i_s, i_l]
            if np.count_nonzero(~np.isnan(diff)) == 0:
                continue
            if ref_test == "ttest":
                p_diff_ref[i_l, i_s] = ttest_1samp(diff)
            else:
                p_diff_ref[i_l, i_s] = signrank(diff)

    yl = ax.get_ylim()
    y_off = np.linspace(yl[1] * 0.9, yl[1] * 0.98, n_feature)
    for i_l in range(n_feature):
        sig = p_diff_ref[i_l, :] < 0.05
        if np.any(sig):
            ax.plot(
                session_id[sig], np.full(np.count_nonzero(sig), y_off[i_l]), "h",
                color=cmap[i_l], markerfacecolor=cmap[i_l], markersize=5,
            )

    if varname is not None and len(varname) == n_feature:
        labels = [f"{v}(pD={_p2s(p_diff[i])},R={r[i]:.2f}(p={_p2s(p_r[i])}))" for i, v in enumerate(varname)]
        first_lines = h_pl
        if first_lines:
            ax.legend(first_lines, labels)

    ax.set_xlabel("Days from start")
    return h_pl, n_vs, p_diff, p_diff_ref, r, p_r
