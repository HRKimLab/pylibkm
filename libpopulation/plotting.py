# Group A: bar/scatter/histogram plotting -- port of plot_bargrp.m,
# plot_barpair.m, plot_barpair_grp.m, plot_scatter.m, plotsqscatter.m,
# plot_histgrp.m, plot_histsig.m, disp_multiple_comparison_results.m. See
# CLAUDE.md for what's intentionally not ported (parametric stats, the
# evalin('base'/'caller') scalar-column-index convenience, inputname()
# auto-labeling).
from __future__ import annotations

from dataclasses import dataclass, field

import matplotlib.pyplot as plt
import warnings

import numpy as np
from scipy import stats as sp_stats

from libtimeseries.colors import get_cmap, resolve_cmap

from .grouping import cols2grp, grp2idx, grpname, grpstats
from .stats import anova_rm, corr_n, friedman_test, gen_reg_line_data, orthogonal_regress, regress_perp, ttest_paired
from .stats import ranksum as _ranksum
from .stats import signrank as _signrank
from .stats import test_same_dist


def _p2s(p: float) -> str:
    """Port of libutil/p2s.m's 'paper_report' formatting mode (the only
    mode this codebase's callers use)."""
    if np.isnan(p):
        return "NaN"
    if p > 0.1:
        return f"{p:.2f}"
    if p > 0.001:
        return f"{p:.3f}"
    if p > 0.0001:
        return f"{p:.4f}"
    return f"{p:.1e}"


def _darker(color, factor: int = 1):
    color = np.asarray(color, dtype=float)
    out = color.copy()
    for _ in range(factor):
        out = out * 0.5
    return out


def _brighter(color, factor: int = 1):
    color = np.asarray(color, dtype=float)
    out = color.copy()
    # brighter.m: v = 0.2 + 0.8*v per step
    for _ in range(factor):
        out = 0.2 + out * 0.8
    return out


def _sigstar(ax, pairs, pvals, bar_x, y_top):
    """Simplified stand-in for the optional `sigstar` package (see the
    top-level libkm CLAUDE.md's dependency list): draws a horizontal bar
    with a centered '*'/'**'/'***' marker per significant pair, stacked
    upward. Cosmetic only -- validated visually, not numerically."""
    if not pairs:
        return
    y_range = ax.get_ylim()[1] - ax.get_ylim()[0]
    for i, ((i1, i2), p) in enumerate(zip(pairs, pvals)):
        y = y_top + y_range * 0.06 * (i + 1)
        x1, x2 = bar_x[i1 - 1], bar_x[i2 - 1]
        ax.plot([x1, x1, x2, x2], [y, y + y_range * 0.01, y + y_range * 0.01, y], color="k", linewidth=1)
        stars = "*" if p >= 0.01 else ("**" if p >= 0.001 else "***")
        ax.text((x1 + x2) / 2, y + y_range * 0.015, stars, ha="center", va="bottom", fontsize=9)


def _atitle(ax, text: str, fontsize: int = 8):
    """Stand-in for libutil/atitle.m: stacks an annotation line above the
    axes' main title rather than replacing it (unlike `ax.set_title`,
    which MATLAB's real `atitle` deliberately doesn't do -- functions like
    plot_barpair call both plot_bargrp's title-setting internals and their
    own atitle lines, and real MATLAB shows all of them stacked).

    Known deviation: real atitle.m conditionally merges a new fragment
    onto the *same* line (`/`-joined) instead of starting a new stacked
    line, whenever the combined fragment length is under its
    MAX_CHAR_LEN=20 -- this always stacks as a new line regardless of
    length. Not implemented -- MATLAB's exact character-count-based
    same-line-vs-new-line branching adds real complexity for a rarely-hit
    case (most fragments used in this codebase, e.g. "N=100, r=0.91
    (p=1.3e-39)", already exceed 20 chars, so the merge branch rarely
    triggers in practice).

    Stacking offset is in points (offset points, via annotate), not axes
    fraction -- a fixed axes-fraction offset (the original implementation)
    gives inconsistent physical spacing across differently-sized axes, and
    was too small on plot_mpsths_table's small, tightly-packed panels: the
    tag-name line landed almost exactly on top of plot_mpsths's own
    "n=.../nHo=.../nTot=..." title, rendering both unreadable (caught by a
    real user report against the pop_DASensor_ramping population grid,
    not by any numeric test -- title text isn't asserted on anywhere in
    this project's test suite)."""
    n = getattr(ax, "_atitle_n", 0)
    offset_pts = 3 + (fontsize + 5) * (n + 1)
    ax.annotate(
        text, xy=(0.5, 1.0), xytext=(0, offset_pts), xycoords="axes fraction",
        textcoords="offset points", fontsize=fontsize, ha="center", annotation_clip=False,
    )
    ax._atitle_n = n + 1


def disp_multiple_comparison_results(mc_sig, yl, ax=None):
    """Port of disp_multiple_comparison_results.m: horizontal significance
    markers between pairs of bar positions."""
    ax = ax or plt.gca()
    mc_sig = np.atleast_2d(np.asarray(mc_sig, dtype=float))
    n = mc_sig.shape[0]
    if n == 0:
        return []
    y_pos = np.linspace(yl[0] + (yl[1] - yl[0]) * 0.83, yl[0] + (yl[1] - yl[0]) * 0.92, n)
    lines = []
    for i in range(n):
        i1, i2, sig = mc_sig[i]
        (line,) = ax.plot([i1, i2], [y_pos[i], y_pos[i]], marker="o", color="k", markersize=4)
        line.set_markerfacecolor("k" if sig else "none")
        lines.append(line)
    return lines


@dataclass
class BarGrpResult:
    grp_means: np.ndarray
    grp_sem: np.ndarray
    p_ref: np.ndarray
    p_diff: float
    mc_sig: np.ndarray | None
    g_r: float = np.nan
    g_p: float = np.nan
    ax: object = None
    p_pair: np.ndarray | None = None


def plot_bargrp(
    y,
    grp=None,
    *,
    is_sig=None,
    y_ref=None,
    yl=None,
    show_individual: bool = True,
    individual_x_width: float = 0.3,
    individual_size: float = 12,
    bar_color=None,
    marker_color=None,
    estimator=None,
    show_mc: int = 3,
    bar_x=None,
    bar_width: float = 0.5,
    test_type: str = "nonpar",
    eb_type: str = "sem",
    y_label: str | None = None,
    use_star: bool = False,
    ax=None,
    rng=None,
    yl_sigstar=None,
) -> BarGrpResult:
    """Port of plot_bargrp.m: bar plot with unpaired group comparisons.

    `yl_sigstar` is accepted and ignored: demo_timecourse_data_analysis.m
    passes it, but plot_bargrp.m has no such option and MATLAB's
    process_varargin silently drops it (a no-op in MATLAB too).

    Not ported: the `evalin('base'/'caller', 'aPD(:,N)')` scalar-column-
    index convenience and `inputname()` auto-labeling (see CLAUDE.md) --
    pass arrays and an explicit `y_label` instead. `r_with_grp` and the
    `bar_color`-not-working note from the MATLAB source are simplified.

    `use_star` (only matters when `y_ref` is set) switches the per-group
    y_ref-comparison marker from MATLAB's default text annotation
    (p-value string + "n=N", always shown) to star markers shown only
    when significant: two stars flanking the bar center for p<0.01, one
    star at the bar center for p<0.05, nothing otherwise.
    """
    y = np.atleast_1d(np.asarray(y, dtype=float))
    if bar_color is None:
        bar_color = np.array([0.73, 0.73, 0.73])
    if marker_color is None:
        marker_color = _darker(bar_color, 4)
    rng = rng or np.random.default_rng()

    if y.ndim == 2 and y.shape[0] > 1 and y.shape[1] > 1:
        n_cond = y.shape[1]
        ids = np.arange(1, n_cond + 1, dtype=float)
        if is_sig is not None:
            is_sig = np.asarray(is_sig, dtype=float)
            is_sig, _ = cols2grp(is_sig, ids)
            is_sig = is_sig.astype(bool)
        y, grp = cols2grp(y, ids)

    grp = np.zeros_like(y) if grp is None else np.atleast_1d(np.asarray(grp, dtype=float))
    is_sig = np.ones(y.shape, dtype=bool) if is_sig is None else np.atleast_1d(np.asarray(is_sig, dtype=bool))

    grp_means, grp_sem, grp_std, gnumel = grpstats(y, grp, ["mean", "sem", "std", "numel"])
    if estimator is not None:
        grp_means = grpstats(y, grp, estimator)
    gname = grpname(grp2idx(grp)[1])
    n_grp = len(grp_means)

    p_ref = np.full(n_grp, np.nan)
    ax = ax or plt.gca()

    if np.all(np.isnan(grp_means)):
        return BarGrpResult(grp_means, grp_sem, p_ref, np.nan, None, ax=ax)

    grpidx, uniq = grp2idx(grp)
    if bar_x is None:
        bar_x = np.arange(1, n_grp + 1, dtype=float)
    else:
        bar_x = np.atleast_1d(np.asarray(bar_x, dtype=float))

    x_pos = np.full(grpidx.shape, np.nan)
    valid = ~np.isnan(grpidx)
    x_pos[valid] = bar_x[(grpidx[valid] - 1).astype(int)]

    ax.bar(bar_x, grp_means, width=bar_width, color=bar_color, edgecolor="none")

    if show_individual:
        # MATLAB sets MarkerFaceAlpha/MarkerEdgeAlpha to 0.25 (not adaptive
        # to N -- individual_size/alpha are both fixed regardless of dot
        # count in the real source too).
        x_offset = rng.random(is_sig.shape) * individual_x_width - individual_x_width / 2
        sig = is_sig & valid
        nsig = (~is_sig) & valid
        ax.scatter(
            x_pos[sig] + x_offset[sig], y[sig], s=individual_size, color=marker_color, marker="o", alpha=0.25,
            linewidths=0.6,
        )
        ax.scatter(
            x_pos[nsig] + x_offset[nsig], y[nsig], s=individual_size, facecolors="none", edgecolors=[marker_color],
            alpha=0.25, linewidths=0.6,
        )

    if eb_type == "sem":
        grp_eb = grp_sem
    elif eb_type == "std":
        grp_eb = grp_std
    else:  # plot_bargrp.m:191
        raise ValueError(f"Unknown errorbar type: {eb_type}")
    ax.errorbar(bar_x, grp_means, yerr=grp_eb, fmt="none", ecolor="k", elinewidth=1.2, capsize=3)

    if yl is None:
        yl = ax.get_ylim()
    else:
        ax.set_ylim(yl)

    n_ol = int(np.count_nonzero((y < yl[0]) | (y > yl[1])))

    p_diff, _, mc_comparison, _, p_pair = test_same_dist(y, grp, test_type=test_type)

    mc_sig = None
    if mc_comparison.size:
        mc_sig = mc_comparison[:, :3]
        if show_mc == 1:
            disp_multiple_comparison_results(mc_sig, yl, ax=ax)
        elif show_mc in (2, 3):
            pairs, pvals = [], []
            n_cond = p_pair.shape[0]
            for i_r in range(n_cond):
                for i_c in range(i_r + 1, n_cond):
                    if show_mc == 2 or p_pair[i_r, i_c] < 0.05:
                        pairs.append((i_r + 1, i_c + 1))
                        pvals.append(p_pair[i_r, i_c])
            _sigstar(ax, pairs, pvals, bar_x, yl[1])

    if y_ref is not None:
        for i_g in range(n_grp):
            vals = y[(x_pos == bar_x[i_g]) & valid]
            vals = vals[~np.isnan(vals)]
            p_ref[i_g] = np.nan if vals.size == 0 else _signrank(vals - y_ref)
        ax.axhline(y_ref, color="k", linestyle="--")
        star_y = yl[0] + (yl[1] - yl[0]) * 0.93
        for i_g in range(n_grp):
            if use_star:
                # plot_bargrp.m:271 stores bar_res.hStar unconditionally, so
                # MATLAB errors ("Unrecognized ... 'hStar'") when the first
                # group with use_star has pRef >= 0.05; here no star is drawn.
                if p_ref[i_g] < 0.01:
                    ax.plot([bar_x[i_g] - 0.12, bar_x[i_g] + 0.12], [star_y, star_y], "h", color=bar_color, markersize=5)
                elif p_ref[i_g] < 0.05:
                    ax.plot(bar_x[i_g], star_y, "h", color=bar_color, markersize=5)
            else:
                n_here = int(np.count_nonzero((x_pos == bar_x[i_g]) & valid & ~np.isnan(y)))
                ax.text(
                    bar_x[i_g], star_y, f"{_p2s(p_ref[i_g])}\nn={n_here}",
                    fontsize=7, ha="center",
                )

    if n_ol == 0:
        ax.set_title(f"N={int(np.sum(gnumel))}, pD={_p2s(p_diff)}")
    else:
        ax.set_title(f"N={int(np.count_nonzero(~np.isnan(y))) - n_ol} (OL={n_ol})(pD={_p2s(p_diff)})")

    if y_label:
        ax.set_ylabel(y_label.replace("_", " "))
    if all(g.replace(".", "", 1).lstrip("-").isdigit() for g in gname):
        ax.set_xticks(bar_x)
    else:
        ax.set_xticks(bar_x)
        ax.set_xticklabels([g.replace("_", " ") for g in gname], rotation=30, ha="right")

    return BarGrpResult(grp_means, grp_sem, p_ref, p_diff, mc_sig, ax=ax, p_pair=p_pair)


@dataclass
class BarPairResult:
    grp_means: np.ndarray
    grp_sem: np.ndarray
    p_ref: np.ndarray
    p_diff: float
    p_pair: np.ndarray
    ax: object = None


def plot_barpair(
    x,
    is_sig=None,
    y_ref=None,
    *,
    yl=None,
    show_individual: bool = True,
    show_mc: int = 3,
    bar_x=None,
    bar_width: float = 0.5,
    test_type: str = "nonpar",
    bar_color=None,
    use_star: bool = False,
    ax=None,
    rng=None,
) -> BarPairResult:
    """Port of plot_barpair.m: bar plot with paired (repeated-measures)
    comparisons. x is [n_obs, n_features]; rows are paired observations.
    """
    x = np.atleast_2d(np.asarray(x, dtype=float))
    if bar_color is None:
        bar_color = np.array([0.5, 0.5, 0.5])
    n_cond = x.shape[1]

    if bar_x is None:
        bar_x = np.arange(1, n_cond + 1, dtype=float)
    elif np.isscalar(bar_x):
        bar_x = np.arange(bar_x, bar_x + n_cond, dtype=float)
    else:
        bar_x = np.atleast_1d(np.asarray(bar_x, dtype=float))

    is_sig_arr = np.ones_like(x, dtype=bool) if is_sig is None else np.asarray(is_sig, dtype=bool)
    v, grp = cols2grp(x, np.arange(1, n_cond + 1, dtype=float))
    is_sig_col, _ = cols2grp(is_sig_arr.astype(float), np.arange(1, n_cond + 1, dtype=float))
    is_sig_col = is_sig_col.astype(bool)

    bar_res = plot_bargrp(
        v, grp, is_sig=is_sig_col, y_ref=y_ref, yl=yl, show_individual=show_individual, use_star=use_star,
        marker_color=bar_color, show_mc=0, bar_x=bar_x, bar_width=bar_width, test_type=test_type,
        individual_x_width=0, ax=ax, rng=rng,
    )
    ax = bar_res.ax

    r_g, p_g, n_r = corr_n(grp, v)
    n_valid_rows = int(np.count_nonzero(np.any(~np.isnan(x), axis=1)))
    _atitle(ax, f"nR={n_valid_rows},rG={r_g:.2f},pG={_p2s(p_g)}")

    if show_individual:
        for i_row in range(x.shape[0]):
            ax.plot(bar_x, x[i_row, :], color=bar_color, alpha=0.25, linewidth=0.9)

    p_pair = np.full((n_cond, n_cond), np.nan)
    p_diff = np.nan
    if test_type == "nonpar":
        b_vr = np.all(~np.isnan(x), axis=1)
        if n_cond > 1 and np.count_nonzero(b_vr) >= 2:
            p_diff = friedman_test(x[b_vr, :])
        for i_r in range(n_cond):
            for i_c in range(i_r + 1, n_cond):
                bv = ~np.isnan(x[:, i_r]) & ~np.isnan(x[:, i_c])
                if not np.any(bv):
                    continue
                p_pair[i_r, i_c] = _signrank(x[bv, i_r], x[bv, i_c])
    elif test_type == "par":
        # plot_barpair.m:143-160: repeated-measures ANOVA + paired t-tests
        b_vr = np.all(~np.isnan(x), axis=1)
        if n_cond > 1:
            p_diff = float(np.atleast_1d(anova_rm(x[b_vr, :]))[0])
        for i_r in range(n_cond):
            for i_c in range(i_r + 1, n_cond):
                bv = ~np.isnan(x[:, i_r]) & ~np.isnan(x[:, i_c])
                if not np.any(bv):
                    continue
                p_pair[i_r, i_c] = ttest_paired(x[bv, i_r], x[bv, i_c])
    else:
        raise NotImplementedError(f"plot_barpair: test_type={test_type!r} is not implemented (MATLAB errors too)")

    if n_cond == 2:
        _atitle(ax, f"pPairD={_p2s(p_pair[0, 1])},pRepD={_p2s(p_diff)}")
    else:
        _atitle(ax, f"pRepD={_p2s(p_diff)}")

    if show_mc and np.all(bar_x == np.arange(1, n_cond + 1)):
        pairs, pvals = [], []
        for i_r in range(n_cond):
            for i_c in range(i_r + 1, n_cond):
                if show_mc == 2 or p_pair[i_r, i_c] < 0.05:
                    pairs.append((i_r + 1, i_c + 1))
                    pvals.append(p_pair[i_r, i_c])
        if show_mc == 1:
            mc_sig = np.array(
                [[i1, i2, float(p_pair[i1 - 1, i2 - 1] < 0.05)] for i1, i2 in pairs]
            ) if pairs else np.empty((0, 3))
            disp_multiple_comparison_results(mc_sig, ax.get_ylim(), ax=ax)
        elif show_mc in (2, 3):
            _sigstar(ax, pairs, pvals, bar_x, ax.get_ylim()[1])

    return BarPairResult(bar_res.grp_means, bar_res.grp_sem, bar_res.p_ref, p_diff, p_pair, ax=ax)


def plot_barpair_grp(
    x,
    grp,
    *,
    show_individual: bool = True,
    test_mode: str = "allpairs",
    color_bars: bool = False,
    test_type: str = "nonpar",
    ax=None,
    rng=None,
):
    """Port of plot_barpair_grp.m.

    test_type is accepted and ignored: plot_barpair_grp.m declares it
    ('nonpar', 'par', 'par_cond') but never reads it -- neither test_mode
    passes it on to plot_barpair/plot_bargrp.

    test_mode='allpairs' delegates to plot_bargrp after combining window/
    group into one composite grouping id, matching MATLAB's
    `g = mesh_time * 100 + mesh_grp`; runs the full pairwise significance
    test across every (window, group) combination and returns a single
    BarGrpResult.

    test_mode='withingrp' instead calls plot_barpair once per outer group,
    clustering each group's bars with a small x-offset within each time
    window (`show_mc=0` -- MATLAB's own comment: "gives pretty plot
    without statistical test"). Returns a list of BarPairResult, one per
    group -- matching MATLAB's own `bar_res(iG)` struct array (a different
    shape than the single-result 'allpairs' case, same as real MATLAB).
    """
    x = np.atleast_2d(np.asarray(x, dtype=float))
    grp = np.atleast_1d(np.asarray(grp, dtype=float))
    grp_idx, uniq = grp2idx(grp)
    n_win = x.shape[1]
    ax = ax or plt.gca()

    if test_mode == "withingrp":
        n_g = int(np.nanmax(grp_idx)) if grp_idx.size and not np.all(np.isnan(grp_idx)) else 0
        cmap = get_cmap(max(n_g, 1))
        if n_g <= 1:
            bar_xs = np.array([0.0])
            bar_width = 0.5
        else:
            bar_xs = np.linspace(-0.3, 0.3, n_g)
            bar_width = (bar_xs[1] - bar_xs[0]) * 0.8

        results = []
        for i_g in range(n_g):
            m = grp_idx == (i_g + 1)
            x_subgrp = x[m, :]
            res = plot_barpair(
                x_subgrp, bar_x=1 + bar_xs[i_g], bar_width=bar_width, bar_color=cmap[i_g], show_mc=0,
                show_individual=show_individual, ax=ax, rng=rng,
            )
            if color_bars:
                for bar in ax.patches[-n_win:]:
                    bar.set_facecolor(cmap[i_g])
            results.append(res)

        ax.set_title(f"nWin = {n_win}, nG = {n_g}", fontsize=9)
        for w in range(2, n_win + 1):
            ax.axvline(w - 0.5, color="k", linestyle="--", linewidth=0.75)
        ax.set_xticks(np.arange(1, n_win + 1))
        ax.set_xlim(0.3, n_win + 0.6)
        return results

    elif test_mode == "allpairs":
        mesh_time, mesh_grp = np.meshgrid(np.arange(1, n_win + 1), grp_idx)
        g = mesh_time * 100 + mesh_grp

        bar_res = plot_bargrp(x.reshape(-1, order="F"), g.reshape(-1, order="F"), show_mc=3, ax=ax, rng=rng)
        n_g = int(np.nanmax(grp_idx))
        bar_res.ax.set_title(f"nWin = {n_win}, nG = {n_g}", fontsize=9)

        n_cond_total = x.size
        cl = [f"W{iw}G{ig}" for iw in range(1, n_win + 1) for ig in range(1, n_g + 1)]
        if len(cl) == n_cond_total or len(cl) == len(bar_res.grp_means):
            bar_res.ax.set_xticks(np.arange(1, len(bar_res.grp_means) + 1))
            bar_res.ax.set_xticklabels(cl[: len(bar_res.grp_means)], fontsize=9, rotation=90)
        return bar_res

    else:
        raise ValueError(f"Unknown test_mode: {test_mode!r}")


@dataclass
class ScatterResult:
    r: float
    p: float
    n: int
    slope: float
    intercept: float
    fitdata: np.ndarray
    ax: object = None
    handles: list = None  # per-group marker artists (MATLAB's 7th output hS)


# MATLAB colour letters are full-saturation RGB; matplotlib's 'g','c','m','y'
# are darker shades, so never pass the letters through.
_MATLAB_COLOR_LETTERS = {"r": (1, 0, 0), "g": (0, 1, 0), "b": (0, 0, 1), "m": (1, 0, 1), "c": (0, 1, 1),
                         "y": (1, 1, 0), "k": (0, 0, 0), "w": (1, 1, 1)}
# MATLAB marker letter -> matplotlib marker ('d' is a full diamond in MATLAB, 'D' here)
_MATLAB_MARKERS = {".": ".", "v": "v", "*": "*", "x": "x", "o": "o", "+": "+", "s": "s", "d": "D",
                   "^": "^", "<": "<", ">": ">", "p": "p", "h": "h"}


def _mlab_num2str(v) -> str:
    v = float(v)
    return str(int(v)) if v == int(v) else f"{v:.5g}"


def _scatter_groups(grp2d, n_valid: int, cmap):
    """plot_scatter.m lines 124-156: the group list and the marker, size and
    colour gscatter gives each group.

    Groups are the unique rows of `grp2d` (NaN rows dropped), in sorted order,
    as grpstats' 'gname' and gscatter list them. Like MATLAB, the group count
    used for the branches is `numel(grp_names)` = #groups x #grp columns.
    Returns (rows [nG, nCol], styles: list of (marker, markersize, rgb), nGrp).
    """
    ok = ~np.any(np.isnan(grp2d), axis=1)
    rows = np.unique(grp2d[ok], axis=0) if np.any(ok) else np.zeros((0, grp2d.shape[1]))
    n_comb, n_div = rows.shape
    n_grp = n_comb * n_div

    def idx_of(col):  # grp2idx(grp_names(:,c)): 0-based index in sorted order
        return np.searchsorted(np.unique(col), col)

    if n_grp < 10 and n_div == 2:
        # first column (subject) -> shape and size, second column -> colour letter
        shapes, letters, sizes = ".v*xo+sd^<>ph", "rgbmcykrgb", [14, 6]
        i1, i2 = idx_of(rows[:, 0]), idx_of(rows[:, 1])
        if np.any(i1 >= len(sizes)):
            raise IndexError("plot_scatter: more than 2 values in grp's first column with nGrp<10 -- "
                             "MATLAB errors too (grp_size has 2 entries)")
        styles = [(shapes[a], sizes[a], _MATLAB_COLOR_LETTERS[letters[b]]) for a, b in zip(i1, i2)]
    elif n_grp == 1:
        size = 14
        if n_valid > 100:
            size = 8
        if n_valid > 1000:
            size = 3
        styles = [(".", size, (0, 0, 0))]
    else:
        gcolor = resolve_cmap(n_grp, cmap)  # get_cmap(nGrp): note nGrp, not the number of groups
        if 3 < n_grp < 12:
            shapes = "v*xo+sd^<>p"
            i1 = idx_of(rows[:, 0])
            marks = [shapes[a % len(shapes)] for a in i1]
        else:
            marks = ["."] * n_comb
        styles = [(marks[i], 9, tuple(gcolor[i % len(gcolor)][:3])) for i in range(n_comb)]
    return rows, styles, n_grp


def _gscatter_line(ax, x, y, marker, size, color):
    """One gscatter group: a marker-only line, MarkerFaceColor 'none'.
    MATLAB fills '.' anyway and draws it at 1/3 of MarkerSize, matplotlib at
    1/2, hence the 2/3 factor for '.'."""
    mk = _MATLAB_MARKERS[marker]
    if mk == ".":
        (h,) = ax.plot(x, y, linestyle="none", marker=".", markersize=size * 2 / 3, color=color)
    else:
        (h,) = ax.plot(x, y, linestyle="none", marker=mk, markersize=size, color=color, markerfacecolor="none")
    return h


def plot_scatter(
    x,
    y,
    grp=None,
    *,
    xl=None,
    yl=None,
    show_individual: bool = True,
    show_grpmean: bool = False,
    regress_type: str = "type2",
    marker_size=None,
    x_label: str | None = None,
    y_label: str | None = None,
    grp_zscore=0,
    show_ci=0,
    grp_lim: int = 25,
    show_regress_ci=0,
    cmap=None,
    ax=None,
    rng=None,
) -> ScatterResult:
    """Port of plot_scatter.m: scatter plot + Spearman correlation +
    regression line. Not ported: the scalar-column-index convenience,
    `inputname()` auto-labeling -- see CLAUDE.md.

    `grp_zscore` (0/1/2/'ymean', matching real MATLAB): mutates x/y
    *in-place per group* before anything else runs (correlation,
    regression, plotting) -- 1 z-scores x and y within each group via
    real MATLAB's `nanzscore.m` (NaN-skipping mean/std, but still ddof=1
    -- confirmed by reading nanzscore.m itself: it calls `nanstd(x,0,dim)`,
    and MATLAB's nanstd flag=0 means N-1, same as plain std's default;
    don't assume NaN-aware implies ddof=0), 2 only mean-centers both,
    'ymean' mean-centers only y. `grp_zscore==1` additionally forces
    `xl=yl=(-3, 3)` and a square aspect ratio (real MATLAB's `axis
    square`), overriding any explicit xl/yl.

    `show_regress_ci` (type2 regression only): also bootstrap the 95% CI of
    slope and intercept (regress_perp.m's 1000-sample bootstrap) and print
    them, like MATLAB; the plot is unchanged. Bootstrap draws come from
    numpy (`rng`), so the CI differs slightly from MATLAB's run to run.

    `show_ci` (0 or a confidence level, `True`/`1` meaning 0.95): adds a
    Fisher-z-transform confidence interval on the Spearman r to the title
    (`SE = 1/sqrt(N-3)` in Fisher-z space) -- doesn't affect the fit or
    returned values, only the title string.
    """
    x = np.atleast_1d(np.asarray(x, dtype=float)).copy()
    y = np.atleast_1d(np.asarray(y, dtype=float)).copy()
    grp = np.zeros_like(x) if grp is None else np.asarray(grp, dtype=float)
    grp2d = grp.reshape(-1, 1) if grp.ndim <= 1 else grp
    grp2d = np.atleast_2d(grp2d) if grp2d.ndim == 2 else grp2d.reshape(len(x), -1)

    if not (isinstance(grp_zscore, str) and grp_zscore == "ymean") and grp_zscore not in (0, 1, 2):
        # MATLAB's switch has no otherwise and silently leaves x/y unchanged;
        # an unsupported value is an error here so no one analyses unnormalised data by mistake
        raise ValueError(f"grp_zscore must be 0, 1, 2 or 'ymean', not {grp_zscore!r}")
    if grp_zscore:
        # MATLAB: [~, ~, grp_idx] = grp2coloridx(grp, grp_lim) -- the first grp
        # column with <= grp_lim values; otherwise everything is one group
        from libtimeseries.grouping import grp2coloridx

        zgrpidx = grp2coloridx(grp2d, grp_lim).grp_idx
        for i_g in range(1, int(np.nanmax(zgrpidx)) + 1) if zgrpidx.size else []:
            m = zgrpidx == i_g
            if grp_zscore == 1:
                sx = np.nanstd(x[m], ddof=1)
                sy = np.nanstd(y[m], ddof=1)
                x[m] = (x[m] - np.nanmean(x[m])) / (sx if sx != 0 else 1.0)
                y[m] = (y[m] - np.nanmean(y[m])) / (sy if sy != 0 else 1.0)
            elif grp_zscore == 2:
                x[m] = x[m] - np.nanmean(x[m])
                y[m] = y[m] - np.nanmean(y[m])
            elif grp_zscore == "ymean":
                y[m] = y[m] - np.nanmean(y[m])

    ax = ax or plt.gca()
    b_valid = ~np.isnan(x) & ~np.isnan(y) & ~np.any(np.isnan(grp2d), axis=1)
    if not np.any(b_valid):
        ax.set_title("N=0")
        return ScatterResult(np.nan, np.nan, 0, np.nan, np.nan, np.full((0, 2), np.nan), ax=ax)

    # MATLAB: setlim(x(:)) -- the data range padded by 7%
    if xl is None:
        xl = tuple(_setlim(x))
    if yl is None:
        yl = tuple(_setlim(y))
    if grp_zscore == 1:
        xl = (-3.0, 3.0)
        yl = (-3.0, 3.0)
        ax.set_box_aspect(1)

    r, p, n = corr_n(x[b_valid], y[b_valid], method="spearman")

    rows, styles, n_grp = _scatter_groups(grp2d, n, cmap)
    masks = [np.all(grp2d == r, axis=1) for r in rows]
    if marker_size is not None:
        styles = [(mk, marker_size, c) for mk, _, c in styles]

    h_s = []
    if show_individual:
        # gscatter(x, y, grp, gcolor, gshape, gsize): one line per group
        for m, (mk, size, color) in zip(masks, styles):
            h_s.append(_gscatter_line(ax, x[m], y[m], mk, size, color))

    g_r = g_p = np.nan
    if show_grpmean and n_grp > 1:
        # gscatter of group means ('.' markers, gsize + 10) + SEM cross in darker(gcolor)
        for m, (mk, size, color) in zip(masks, styles):
            xm, ym = x[m], y[m]
            mx, my = np.nanmean(xm), np.nanmean(ym)
            ex = np.nanstd(xm, ddof=1) / np.sqrt(np.sum(~np.isnan(xm)))
            ey = np.nanstd(ym, ddof=1) / np.sqrt(np.sum(~np.isnan(ym)))
            _gscatter_line(ax, [mx], [my], ".", size + 10, color)
            dark = tuple(0.8 * np.asarray(color, dtype=float))   # darker.m
            ax.plot([mx, mx], [my - ey, my + ey], color=dark)
            ax.plot([mx - ex, mx + ex], [my, my], color=dark)
        means = np.array([[np.nanmean(x[m]), np.nanmean(y[m])] for m in masks])
        g_r, g_p, _ = corr_n(means[:, 0], means[:, 1], method="spearman")

    ax.set_xlim(xl)
    ax.set_ylim(yl)

    if len(np.unique(x[b_valid])) <= 1 or len(np.unique(y[b_valid])) <= 1:
        regress_type = "none"

    slope, intercept = np.nan, np.nan
    if regress_type == "type1":
        slope, intercept = np.polyfit(x[b_valid], y[b_valid], 1)
    elif regress_type == "type2":
        if show_regress_ci:
            slope, intercept, sl_ci, itc_ci = regress_perp(x[b_valid], y[b_valid], rng=rng)[:4]
            print(f"slope: {slope:.2f} [{sl_ci[0]:.2f} {sl_ci[1]:.2f}], "
                  f"intercept: {intercept:.2f} [{itc_ci[0]:.2f} {itc_ci[1]:.2f}]")
        else:
            slope, intercept = orthogonal_regress(x[b_valid], y[b_valid])
    elif regress_type != "none":
        raise ValueError(f"Unknown regress_type: {regress_type!r}")

    fitdata = np.full((10, 4), np.nan)
    if regress_type != "none":
        line_xy = gen_reg_line_data(slope, intercept, xl, yl)
        ax.plot(line_xy[:, 0], line_xy[:, 1], "k:")
        fitdata = np.full((10, 4), np.nan)
        fitdata[:, :2] = line_xy
        fitdata[0, 2] = n
        fitdata[1, 2] = r
        fitdata[2, 2] = p
        fitdata[0, 3] = slope
        fitdata[1, 3] = intercept

    ci_bracket = ""
    if show_ci:
        ci_level = 0.95 if show_ci == 1 else float(show_ci)
        if n > 3:
            ste = 1.0 / np.sqrt(n - 3)
            z_crit = sp_stats.norm.ppf(ci_level)
            r_ub = np.tanh(np.arctanh(r) + z_crit * ste)
            r_lb = np.tanh(np.arctanh(r) - z_crit * ste)
            ci_bracket = f"[{r_lb:.2f} {r_ub:.2f}]"

    n_ol = int(np.count_nonzero((x[b_valid] < xl[0]) | (x[b_valid] > xl[1]) | (y[b_valid] < yl[0]) | (y[b_valid] > yl[1])))
    if n_ol == 0:
        ax.set_title(f"N={n}, r={r:.2f}{ci_bracket} (p={_p2s(p)})")
    else:
        ax.set_title(f"N={n - n_ol} (OL={n_ol}), r={r:.2f}{ci_bracket} (p={_p2s(p)})")

    if not np.isnan(g_r):
        _atitle(ax, f"gN={n_grp},gR={g_r:.2f}({_p2s(g_p)})")

    if show_individual and 1 <= n_grp < 10:
        # plot_scatter.m:276-300. Labels use grp_names{iG} with a linear index,
        # i.e. the first grp column, as in MATLAB; N counts rows where x+y is not NaN.
        labels = []
        for r_, m in zip(rows, masks):
            r_g2, p_g2, _ = corr_n(x[m], y[m])
            n_g2 = int(np.sum(~np.isnan(x[m] + y[m])))
            labels.append(f"{_mlab_num2str(r_[0])} (N={n_g2}, r={r_g2:.2f}, p={_p2s(p_g2)})")
        loc = "upper left" if (r > 0 and p < 0.1) else "upper right" if (r < 0 and p < 0.1) else "best"
        ax.legend(h_s, labels, fontsize=7, loc=loc, frameon=False)

    if x_label:
        ax.set_xlabel(x_label.replace("_", " "))
    if y_label:
        ax.set_ylabel(y_label.replace("_", " "))

    return ScatterResult(r, p, n, slope, intercept, fitdata, ax=ax, handles=h_s)


@dataclass
class SqScatterResult(ScatterResult):
    p_sr: float = np.nan


def _setlim(x):
    """Port of libutil/setlim.m: [min, max] padded by 7% of the range (1 if
    the range is 0); [-1, 1] with a warning when every value is NaN."""
    x = np.asarray(x, dtype=float).ravel()
    if np.all(np.isnan(x)):
        warnings.warn("setlim: all values are NaN.")
        return np.array([-1.0, 1.0])
    lo, hi = np.nanmin(x), np.nanmax(x)
    margin = (hi - lo) * 0.07
    if margin == 0:
        margin = 1.0
    return np.array([lo - margin, hi + margin])


def plotsqscatter(
    x,
    y,
    grp=None,
    *,
    xl=None,
    show_individual: bool = True,
    show_grpmean: bool = False,
    regress_type: str = "type2",
    marker_size=None,
    test_type: str = "nonpar",
    grp_zscore=0,
    show_regress_ci=0,
    cmap=None,
    ax=None,
    rng=None,
) -> SqScatterResult:
    """Port of plotsqscatter.m: plot_scatter with equal x/y range and a
    diagonal reference line, plus a paired x-vs-y test."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    y = np.atleast_1d(np.asarray(y, dtype=float))

    if xl is None:
        ranges = np.concatenate([_setlim(x), _setlim(y)])
        xl = (float(ranges.min()), float(ranges.max()))
    yl = xl
    if grp_zscore == 1:
        xl = yl = (-3.0, 3.0)

    ax = ax or plt.gca()
    res = plot_scatter(
        x, y, grp, xl=xl, yl=yl, show_individual=show_individual, show_grpmean=show_grpmean,
        regress_type=regress_type, marker_size=marker_size, grp_zscore=grp_zscore,
        show_regress_ci=show_regress_ci, cmap=cmap, ax=ax, rng=rng,
    )
    ax.set_xlim(xl)
    ax.set_ylim(yl)
    ax.plot(xl, yl, "k--", linewidth=0.75)
    ax.set_aspect("equal", adjustable="box")

    b_valid = ~np.isnan(x) & ~np.isnan(y)
    if not np.any(b_valid):
        p_sr = np.nan
    elif test_type == "nonpar":
        p_sr = _signrank(x[b_valid], y[b_valid])
    elif test_type == "par":
        # MATLAB: [~, pSR] = ttest(x, y) -- paired t-test
        p_sr = ttest_paired(x, y)
    else:
        # 'par_cond' (listed in MATLAB's comment) has no case in the switch, so
        # MATLAB fails with pSR undefined; anything else does too.
        raise ValueError(f"plotsqscatter: test_type={test_type!r} is not supported (MATLAB errors too)")

    ax.text(0.02, 1.06, f"x<>y (p={_p2s(p_sr)})", transform=ax.transAxes, fontsize=8)

    return SqScatterResult(res.r, res.p, res.n, res.slope, res.intercept, res.fitdata, ax=ax, handles=res.handles,
                           p_sr=p_sr)


def plot_histgrp(x, grp, edges=None, x_ref=None, *, estimator=None, ax=None):
    """Port of plot_histgrp.m: per-group histogram + median markers +
    group-difference and (optional) vs-x_ref significance tests."""
    estimator = estimator or np.median
    x = np.atleast_1d(np.asarray(x, dtype=float))
    grp = np.ones_like(x) if grp is None else np.atleast_1d(np.asarray(grp, dtype=float))

    b_valid = ~np.isnan(x) & ~np.isnan(grp)
    x = x[b_valid]
    grp = grp[b_valid]

    grpidx, uniq = grp2idx(grp)
    gname = grpname(uniq)
    n_grp = len(gname)

    gmedian = grpstats(x, grp, estimator)
    gnumel = grpstats(x, grp, "numel")
    tot_median = float(estimator(x)) if x.size else np.nan
    median_x = np.append(gmedian, tot_median)

    p_diff, b_non_equal_var, _, _, _ = test_same_dist(x, grp)

    p_median = np.full(n_grp + 1, np.nan)
    if x_ref is not None and x.size:
        p_median[0] = _signrank(x - x_ref)
        for i_g in range(n_grp):
            vals = x[grpidx == (i_g + 1)]
            p_median[i_g + 1] = np.nan if vals.size == 0 else _signrank(vals - x_ref)

    ax = ax or plt.gca()
    if edges is None:
        n, bin_edges = np.histogram(x, bins=10)
        center = (bin_edges[:-1] + bin_edges[1:]) / 2
        for i_g in range(n_grp):
            vals = x[grpidx == (i_g + 1)]
            n_g_hist, _ = np.histogram(vals, bins=bin_edges)
        xl = (bin_edges[0], bin_edges[-1])
    else:
        edges = np.asarray(edges, dtype=float)
        center = edges + np.diff(edges[:2])[0] / 2
        xl = (edges[0], edges[-1] + np.diff(edges[:2])[0])

    cmap = get_cmap(max(n_grp, 1))
    width = (center[1] - center[0]) * 0.8 / max(n_grp, 1) if len(center) > 1 else 0.8
    n_out = np.zeros((len(center), n_grp))
    for i_g in range(n_grp):
        vals = x[grpidx == (i_g + 1)]
        if edges is None:
            counts, _ = np.histogram(vals, bins=bin_edges)
        else:
            counts, _ = np.histogram(vals, bins=np.append(edges, edges[-1] + np.diff(edges[:2])[0]))
        n_out[:, i_g] = counts
        ax.bar(center + (i_g - (n_grp - 1) / 2) * width, counts, width=width, color=cmap[i_g], label=f"{gname[i_g]}, N={int(gnumel[i_g])}")

    ax.set_xlim(xl)
    n_ol = int(np.count_nonzero((x < xl[0]) | (x > xl[1])))

    # Capture and lock ylim before the median-marker triangles (plotted
    # slightly above the tallest bar) -- confirmed against real MATLAB
    # output that plotting them does not expand its ylim either, so
    # matplotlib's default autoscale-on-plot must be prevented from
    # inflating it here to match.
    yl = ax.get_ylim()
    ax.set_ylim(yl)
    ax.plot(tot_median, yl[1] * 1.1, "v", color="k", markerfacecolor=("k" if (x_ref is not None and p_median[0] < 0.05) else "none"))
    for i_g in range(n_grp):
        mfc = cmap[i_g] if (x_ref is not None and p_median[i_g + 1] < 0.05) else "none"
        ax.plot(gmedian[i_g], yl[1] * 1.03, "v", color=cmap[i_g], markerfacecolor=mfc, linewidth=1)

    if x_ref is not None:
        ax.axvline(x_ref, color="k", linestyle=":")

    ax.legend(fontsize=8)
    if n_ol == 0:
        ax.set_title(f"N={int(np.count_nonzero(b_valid))}")
    else:
        ax.set_title(f"N={int(np.count_nonzero(b_valid)) - n_ol} (OL={n_ol})")

    subtitle = ""
    if not np.isnan(p_median[0]):
        subtitle = f"v={tot_median:.2f}(p={_p2s(p_median[0])})"
    elif n_grp == 1:
        subtitle = f"v={tot_median:.2f}"
    if not np.isnan(p_diff) and n_grp == 2:
        subtitle += " M.W.U" if not b_non_equal_var else " K.S."
        subtitle += f" (p={p_diff:.2f})"
    elif not np.isnan(p_diff):
        subtitle += f" K.W. (p={p_diff:.2f})"
    if subtitle:
        ax.text(0.5, 1.08, subtitle, transform=ax.transAxes, ha="center", fontsize=8)

    ax.set_ylabel("# of cases")
    # plot_histgrp.m:198 -- avoid fractional (.5) y-tick labels on a short
    # count range.
    cur_yl = ax.get_ylim()
    if cur_yl[1] <= 5:
        ax.set_yticks(np.arange(0, int(np.ceil(cur_yl[1])) + 1))
    return n_out, center, median_x, p_diff, p_median, ax


def plot_histsig(x, is_sig=None, edges=None, x_ref=None, bar_color=None, *, ax=None):
    """Port of plot_histsig.m: histogram stacked by significance mask,
    plus an (optional) vs-x_ref significance test."""
    x = np.atleast_1d(np.asarray(x, dtype=float))
    is_sig = ~np.isnan(x) if is_sig is None else np.atleast_1d(np.asarray(is_sig, dtype=bool))
    bar_color = np.array([0, 0, 0]) if bar_color is None else np.asarray(bar_color, dtype=float)

    b_valid = ~np.isnan(x) & ~np.isnan(is_sig.astype(float))
    x = x[b_valid]
    is_sig = is_sig[b_valid]
    n_ns = int(np.count_nonzero(~is_sig))
    n_sig = int(np.count_nonzero(is_sig))

    ax = ax or plt.gca()
    if edges is None:
        _, bin_edges = np.histogram(x, bins=10)
        xl = None
    else:
        edges = np.asarray(edges, dtype=float)
        step = np.diff(edges[:2])[0]
        bin_edges = np.append(edges, edges[-1] + step)
        xl = (edges[0], edges[-1] + step)

    n_ns_hist, _ = np.histogram(x[~is_sig], bins=bin_edges)
    n_sig_hist, _ = np.histogram(x[is_sig], bins=bin_edges)
    center = (bin_edges[:-1] + bin_edges[1:]) / 2
    width = (bin_edges[1] - bin_edges[0]) * 0.8

    ax.bar(center, n_ns_hist, width=width, facecolor="white", edgecolor=bar_color, linewidth=1.2)
    ax.bar(center, n_sig_hist, width=width, bottom=n_ns_hist, facecolor=bar_color, edgecolor=bar_color, linewidth=1.2)

    n_ol = 0
    if xl is not None:
        ax.set_xlim(xl)
        n_ol = int(np.count_nonzero((x < edges[0]) | (x > edges[-1])))

    median_x = float(np.median(x)) if x.size else np.nan
    p_diff = _signrank(x - x_ref) if (x_ref is not None and x.size) else np.nan

    yl = ax.get_ylim()
    marker_face = "k" if p_diff < 0.05 else "none"
    ax.plot(median_x, yl[1] * 1.1, "v", markeredgecolor="k", markerfacecolor=marker_face, markersize=6)
    if x_ref is not None:
        ax.axvline(x_ref, color="k", linestyle="--")
        ax.set_ylim(yl[0], yl[1] * 1.2)

    if n_ol == 0:
        title = f"N={x.size}, v={median_x:.2f}"
    else:
        title = f"N={x.size - n_ol} (OL={n_ol}), v={median_x:.2f}"
    if not np.isnan(p_diff):
        title += f" (p={_p2s(p_diff)})"
    ax.set_title(title, fontsize=9)
    if n_ns != 0:
        ax.legend([f"NS, N={n_ns}", f"Sig, N={n_sig}"], fontsize=8)
    ax.set_ylabel("# of cases")

    return n_ns_hist + n_sig_hist, center, median_x, p_diff


@dataclass
class SqScatterHistResult:
    b: float  # slope (regress_perp)
    a: float  # intercept
    bint: np.ndarray
    aint: np.ndarray
    r: float  # Pearson r (regress_perp's corrcoef)
    p: float
    fig: object = None


def plotsqscatter_hist(x, y, grp=None, *, xl=None, histbin=None, ref=None, xsig=None, ysig=None,
                       x_label=None, y_label=None, rng=None) -> SqScatterHistResult:
    """Port of plotsqscatter_hist.m: a new setfig(2, 2) figure with a text
    panel (regression line and its bootstrap CIs), the x histogram, the y
    histogram (plot_histsig when xsig/ysig is given, else plot_histgrp by
    grp) and plotsqscatter(x, y, grp, xl). Axes get MATLAB's tags as gid:
    'desc', 'hist', 'hist', 'scatter'.

    Histogram edges are linspace(min(xl), max(xl), 10), or
    min(xl):histbin:max(xl) when histbin is given. The CIs come from
    regress_perp's bootstrap (numpy RNG), so they differ slightly from
    MATLAB's. Not ported: the scalar-column-index / inputname() labeling
    (pass x_label/y_label).
    """
    from libtimeseries.psth_ops import _matlab_colon
    from libutil.setfig import gna, setfig

    x = np.atleast_1d(np.asarray(x, dtype=float))
    y = np.atleast_1d(np.asarray(y, dtype=float))
    if xl is None:
        raise ValueError("plotsqscatter_hist: xl is required (MATLAB's min(xl) errors on empty xl)")
    if histbin is None:
        hist_edges = np.linspace(min(xl), max(xl), 10)
    else:
        hist_edges = _matlab_colon(min(xl), histbin, max(xl))

    fig = setfig(2, 2)
    ax_desc = gna()
    ax_desc.set_gid("desc")
    for v, sig, lab in ((x, xsig, x_label), (y, ysig, y_label)):
        ax = gna()
        if sig is not None:
            plot_histsig(v, sig, hist_edges, ref, ax=ax)
        else:
            plot_histgrp(v, grp, hist_edges, ref, ax=ax)
        if lab:
            ax.set_xlabel(lab)
        ax.set_gid("hist")
    ax = gna()
    plotsqscatter(x, y, grp, xl=xl, ax=ax)
    if x_label:
        ax.set_xlabel(x_label)
    if y_label:
        ax.set_ylabel(y_label)
    ax.set_gid("scatter")

    b_v = ~np.isnan(x) & ~np.isnan(y)
    b, a, bint, aint, r, p = regress_perp(x[b_v], y[b_v], rng=rng)
    lines = []
    if x_label:
        lines.append(f"X: {x_label.replace('_', '-')}")
    if y_label:
        lines.append(f"Y: {y_label.replace('_', '-')}")
    lines += [f"y = {b:f} x + {a:f}", f"CI slope: [{bint[0]:f} {bint[1]:f}]", f"CI itc: [{aint[0]:f} {aint[1]:f}]"]
    for i, s in enumerate(lines):
        ax_desc.text(0, 1 - 0.1 * i, s, transform=ax_desc.transAxes, fontsize=8, va="center")
    ax_desc.axis("off")
    return SqScatterHistResult(b, a, bint, aint, r, p, fig=fig)

