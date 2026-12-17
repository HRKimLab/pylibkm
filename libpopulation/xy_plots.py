# Group B: xy/line (tuning-curve) plots -- port of draw_errorbar.m
# (libtimeseries in MATLAB, shared dependency), plot_xygrp.m,
# plot_xmygrp.m, plot_xyerr.m, plot_xmyerr.m. See CLAUDE.md for what's
# intentionally not ported (draw_errorbar's 'patch_tp' mode).
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np

from libtimeseries.colors import get_cmap

from .grouping import grp2idx, grpstats
from .plotting import _brighter, _darker


def _nansem(y, axis=0):
    n = np.sum(~np.isnan(y), axis=axis)
    with np.errstate(invalid="ignore", divide="ignore"):
        sem = np.nanstd(y, axis=axis, ddof=1) / np.sqrt(n)
    return np.where(n > 1, sem, 0.0 if np.isscalar(n) else np.where(n == 1, 0.0, np.nan))


def draw_errorbar(x, mean_rsp, sem_rsp, color, errbar_type: str = "line", ax=None):
    """Port of draw_errorbar.m: 'bar'/'line'/'none'/'patch'/'patch_tp'.
    'patch_tp' is errorbar_patch_transparent.m (a see-through SEM band)."""
    ax = ax or plt.gca()
    x = np.asarray(x, dtype=float)
    mean_rsp = np.asarray(mean_rsp, dtype=float)
    if mean_rsp.size == 0:
        return None
    sem_rsp = np.asarray(sem_rsp, dtype=float) if sem_rsp is not None else None

    if errbar_type == "bar":
        eb = ax.errorbar(x, mean_rsp, yerr=sem_rsp, color=color)
        return eb.lines[0]
    elif errbar_type == "none":
        (line,) = ax.plot(x, mean_rsp, color=color)
        return line
    elif errbar_type == "patch":
        (line,) = ax.plot(x, mean_rsp, color=color)
        if sem_rsp is not None:
            ax.fill_between(x, mean_rsp - sem_rsp, mean_rsp + sem_rsp, color=color, alpha=0.3, linewidth=0)
        return line
    elif errbar_type == "patch_tp":
        # errorbar_patch_transparent.m: patch in the line colour, FaceAlpha 0.3,
        # no edge; mean line drawn after. Returns the mean line (MATLAB h(1)).
        x1, m1 = x.ravel(), mean_rsp.ravel()
        if sem_rsp is not None:
            e1 = sem_rsp.ravel()
            ax.fill(np.r_[x1, x1[::-1]], np.r_[m1 + e1, (m1 - e1)[::-1]], color=color, alpha=0.3,
                    edgecolor="none")
        (line,) = ax.plot(x1, m1, color=color)
        return line
    elif errbar_type == "line":
        (line,) = ax.plot(x, mean_rsp, color=color, linewidth=1)
        if sem_rsp is not None:
            ax.plot(x, mean_rsp + sem_rsp, linestyle=":", color=color)
            ax.plot(x, mean_rsp - sem_rsp, linestyle=":", color=color)
        return line
    else:
        raise NotImplementedError(f"draw_errorbar: errbar_type={errbar_type!r} is not ported -- see CLAUDE.md")


def plot_xygrp(x, y, grp=None, errbar_type: str = "sem", *, show_individual: bool = False, individual_size: float = 20, ax=None):
    """Port of plot_xygrp.m: per-group line+errorbar plot. `errbar_type`
    here is the grpstats statistic name ('sem'/'std'), not a
    draw_errorbar visual style -- matches the MATLAB source, which always
    draws with a plain errorbar regardless."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    y = np.atleast_1d(np.asarray(y, dtype=float))
    grp = np.ones_like(x) if grp is None else np.atleast_1d(np.asarray(grp, dtype=float))

    grpidx, uniq_grp = grp2idx(grp)
    b_valid = ~np.isnan(x) & ~np.isnan(y) & ~np.isnan(grpidx)
    n_g = uniq_grp.size
    cmap = np.zeros((1, 3)) if n_g <= 1 else plt.get_cmap("jet")(np.linspace(0, 1, n_g))[:, :3]

    ax = ax or plt.gca()
    h_p = []
    xye = []
    for i_g in range(n_g):
        m = (grpidx == i_g + 1) & b_valid
        xv, yv = x[m], y[m]
        ux = np.unique(xv)
        mean_y = grpstats(yv, xv, "mean")
        err_y = grpstats(yv, xv, errbar_type)
        color = cmap[i_g]
        if show_individual:
            ax.scatter(xv, yv, s=individual_size, color=_brighter(color, 2), marker="o")
        (line,) = ax.plot(ux, mean_y, "-o", color=color)
        ax.errorbar(ux, mean_y, yerr=err_y, color=color, fmt="none")
        h_p.append(line)
        xye.append((ux, mean_y, err_y))

    ax.legend(h_p, [f"{v:g}" for v in uniq_grp])
    ax.set_title(f"N={int(np.count_nonzero(b_valid))}, nG={n_g}")
    return h_p, xye


def _column_estimate(estimator, y):
    """MATLAB applies estimator (e.g. @nanmedian) to a matrix column by
    column; numpy reductions need axis=0 for that."""
    try:
        out = estimator(y, axis=0)
    except TypeError:
        out = estimator(y)
    out = np.ravel(out)
    if out.size != y.shape[1]:
        raise ValueError(f"estimator returned {out.size} values for {y.shape[1]} columns (it should work column-wise)")
    return out


def plot_xmygrp(
    x,
    y,
    grp=None,
    *,
    sline: str = "-",
    show_individual: bool = True,
    show_average: bool = True,
    grp_name=None,
    brighter_order: int = 3,
    estimator=None,
    errbar_type: str = "patch",
    ax=None,
):
    """Port of plot_xmygrp.m: per-group mean+/-SEM line plot from matrix
    (observation x time) data, with individual traces underneath."""
    estimator = estimator or (lambda a: np.nanmean(a, axis=0))
    x = np.atleast_1d(np.asarray(x, dtype=float))
    y = np.atleast_2d(np.asarray(y, dtype=float))
    grp = np.ones(y.shape[0]) if grp is None else np.atleast_1d(np.asarray(grp, dtype=float))

    uniq_grp = np.unique(grp[~np.isnan(grp)])
    cmap = get_cmap(max(len(uniq_grp), 1))

    ax = ax or plt.gca()
    ax.cla()

    if show_individual:
        for i_g, g in enumerate(uniq_grp):
            m = grp == g
            for row in y[m]:
                ax.plot(x, row, sline, color=_brighter(cmap[i_g], brighter_order))

    h_avg = []
    cl = []
    for i_g, g in enumerate(uniq_grp):
        m = grp == g
        n_here = int(np.count_nonzero(np.any(y[m] != 0, axis=1))) if np.any(m) else 0
        cl.append(f"{g:.2f}, n={n_here}")
        if show_average:
            mean_row = _column_estimate(estimator, y[m])
            sem_row = _nansem(y[m])
            h = draw_errorbar(x, mean_row, sem_row, cmap[i_g], errbar_type, ax=ax)
            h_avg.append(h)

    if grp_name:
        cl = list(grp_name)
    if h_avg:
        ax.legend(h_avg, cl)
    ax.set_title(f"n={int(np.count_nonzero(np.any(~np.isnan(y), axis=1)))}")
    return h_avg


def plot_xyerr(x, y, *, errbar: str = "sem", errbar_type: str = "bar", estimator=None, ax=None):
    """Port of plot_xyerr.m: mean+/-errorbar for each unique x value."""
    estimator = estimator or np.mean
    x = np.atleast_1d(np.asarray(x, dtype=float))
    y = np.atleast_1d(np.asarray(y, dtype=float))

    ux = np.unique(x[~np.isnan(x)])
    m_g = grpstats(y, x, estimator)
    sem_g = grpstats(y, x, errbar)

    ax = ax or plt.gca()
    ax.plot(ux, m_g, "o", markersize=4)
    draw_errorbar(ux, m_g, sem_g, np.array([0.0, 0.0, 0.0]), errbar_type, ax=ax)
    ax.set_title(f"N={x.size}, nG={ux.size}")
    return ux, m_g, sem_g


def plot_xmyerr(
    x,
    y,
    *,
    color=None,
    errbar_type: str = "line",
    individual_style: str = "o",
    show_individual: bool = True,
    estimator=None,
    ax=None,
):
    """Port of plot_xmyerr.m: single averaged mean+/-SEM line from matrix
    (observation x time) data."""
    estimator = estimator or (lambda a: np.nanmean(a, axis=0))
    c = np.array([0.0, 0.0, 0.0]) if color is None else np.asarray(color, dtype=float)
    x = np.atleast_1d(np.asarray(x, dtype=float))
    y = np.atleast_2d(np.asarray(y, dtype=float))

    ax = ax or plt.gca()
    if show_individual:
        for row in y:
            ax.plot(x, row, individual_style, color=_brighter(c, 3), markersize=5)

    m_y = estimator(y)
    n_t = np.sum(~np.isnan(y), axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        sem_y = np.nanstd(y, axis=0, ddof=1) / np.sqrt(n_t)

    ax.plot(x, m_y, color=c, linewidth=2)
    draw_errorbar(x, m_y, sem_y, _darker(c, 3), errbar_type, ax=ax)
    ax.set_title(f"N={int(np.min(n_t))}-{int(np.max(n_t))}, med={float(np.median(n_t)):.1f}")
    return m_y, sem_y


def plot_mxmygrp(x, y, grp=None, sline: str = "-", ax=None):
    """Port of plot_mxmygrp.m: plot each row of x against the same row of y,
    colored by row group (jet colormap, groups from mgrp2idx), legend per
    group. Rows whose grp is all NaN are dropped (MATLAB drops them from grp
    only, which misaligns x/y rows when any are NaN; here x/y are dropped too).
    Returns (handles, u_grp)."""
    from matplotlib import colormaps

    from .grouping import mgrp2idx

    ax = ax or plt.gca()
    x, y = np.atleast_2d(np.asarray(x, dtype=float)), np.atleast_2d(np.asarray(y, dtype=float))
    if x.shape[1] != y.shape[1]:
        raise ValueError(f"size(x,2): {x.shape[1]} should be same as size(y,2): {y.shape[1]}")
    grp = np.ones((x.shape[0], 1)) if grp is None else np.asarray(grp, dtype=float).reshape(y.shape[0], -1)
    bv = np.any(~np.isnan(grp), axis=1)
    x, y = x[bv], y[bv]
    gi, u_grp, labels = mgrp2idx(grp[bv])
    n = u_grp.shape[0]
    cmap = colormaps["jet"](np.linspace(0, 1, n)) if n > 1 else colormaps["jet"]([0.0])
    ax.cla()
    handles = []
    for i_g in range(1, n + 1):
        b = gi == i_g
        lines = ax.plot(x[b].T, y[b].T, sline, color=cmap[i_g - 1][:3])
        handles.append(lines[0] if lines else None)
    ax.legend([h for h in handles if h is not None], [l for h, l in zip(handles, labels) if h is not None])
    return handles, u_grp
