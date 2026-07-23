# Port of Z:\km_lab\km_internal\analysis_general\plotm_xsession.m -- lives
# in protocol_general/ (not libkm/, not protocol_specific/DARamping/) per
# this project's file-organization rule, since the real .m file lives
# under km_internal/analysis_general/, neither of the two mirrored trees.
# First real caller in this port: protocol_specific/DARamping/pop_DASensor_ramping.py.
from __future__ import annotations

import numpy as np
from scipy import stats as sp_stats

from libpopulation.plotting import _p2s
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
    session, 1-based).
    """
    import matplotlib.pyplot as plt

    ax = ax or plt.gca()
    mX = np.asarray(mX, dtype=float)
    n_feature = mX.shape[2]
    n_day = mX.shape[1]
    session_id = np.arange(1, n_day + 1)
    if estimator is None:
        estimator = lambda a: np.nanmean(a, axis=0)  # noqa: E731
    is_mean_estimator = estimator is None or getattr(estimator, "__name__", "") in ("<lambda>", "nanmean", "mean")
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

        if is_mean_estimator:
            for i_s in range(n_day):
                diff = mX[:, idx_ref, i_l] - mX[:, i_s, i_l]
                if np.count_nonzero(~np.isnan(diff)) > 0:
                    _, p_diff_ref[i_l, i_s] = sp_stats.ttest_1samp(diff, 0, nan_policy="omit")
        else:
            for i_s in range(n_day):
                diff = mX[:, idx_ref, i_l] - mX[:, i_s, i_l]
                diff = diff[~np.isnan(diff)]
                if diff.size > 0:
                    _, p_diff_ref[i_l, i_s] = sp_stats.wilcoxon(diff)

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
