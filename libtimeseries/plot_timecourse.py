# Non-MD (single-channel) raster+PSTH plotting layer -- port of
# libtimeseries/plot_timecourse.m and its plotting helpers. See CLAUDE.md
# for what's intentionally not ported (statistical overlay, table-based
# grp, stream_2D/stream_lineplot/hist plotting branches, Parts 2-4 of
# demo_timecourse_data_analysis.m).
from dataclasses import dataclass

import numpy as np

from .avggrp import Psth, compute_avggrp
from .colors import get_parula_cmap
from .grouping import grp2coloridx
from .rate import compute_rate, conv2rate
from libpopulation.xy_plots import draw_errorbar

_EVENT_COLORS = ["r", "g", "m", "c", "y", "k"] * 3  # cycles with _EVENT_MARKERS below
_EVENT_MARKERS = ["x", "x", "x", "x", "x", "x", "+", "+", "+", "+", "+", "+", "v", "v", "v", "v", "v", "v"]


@dataclass
class PlotTimecourseResult:
    axes: object
    psth: Psth
    quant_res: np.ndarray | None = None


def get_plot_range(psth: Psth, adj_xl: bool = True):
    """Port of libtimeseries/get_plot_range.m: suggest (xl, yl) axis ranges from a Psth."""
    x = psth.x
    xl = (0.0, 1.0)
    yl = (0.0, 1.0)
    if np.all(np.isnan(x)):
        return xl, yl

    n_trial = psth.rate_rsp.shape[0]
    valid_frac = np.sum(psth.numel, axis=0) > n_trial * 0.05
    idx_valid = np.flatnonzero(valid_frac)
    if adj_xl and idx_valid.size and x[idx_valid[0]] < x[idx_valid[-1]]:
        xl = (float(x[idx_valid[0]]), float(x[idx_valid[-1]]))
    else:
        xl = (float(x[0]), float(x[-1]))

    b_vx = (x >= xl[0]) & (x <= xl[1])

    n_group = psth.mean.shape[0]
    is_valid = np.zeros_like(psth.mean, dtype=bool)
    for i_g in range(n_group):
        v = ~np.isnan(psth.mean[i_g]) & ~np.isnan(psth.sem[i_g])
        with np.errstate(invalid="ignore"):
            n_max_t = np.nanmax(psth.numel[i_g]) if psth.numel[i_g].size else np.nan
        if not np.isnan(n_max_t) and n_max_t > 10:
            v = v & (psth.numel[i_g] > n_max_t * 0.1)
        is_valid[i_g] = v

    if not np.any(is_valid):
        return xl, yl

    m_max = np.nanmax(psth.mean[is_valid])
    m_min = np.nanmin(psth.mean[is_valid])
    m_p2p = (m_min - (m_max - m_min) * 0.1, m_max + (m_max - m_min) * 0.1)

    mean_bvx = psth.mean[:, b_vx]
    sem_bvx = psth.sem[:, b_vx]
    if mean_bvx.size:
        with np.errstate(invalid="ignore"):
            m_max_sem = np.nanmax(mean_bvx + sem_bvx * 1.1)
            m_min_sem = np.nanmin(mean_bvx - sem_bvx * 1.1)
        yl2 = max(m_p2p[1], m_max_sem)
        yl1 = min(m_p2p[0], m_min_sem)
        if not (np.isnan(yl1) or np.isnan(yl2)) and yl1 != yl2:
            yl = (float(yl1), float(yl2))

    return xl, yl


def image_continuous_array(
    x,
    array_resp,
    grp_idx=None,
    *,
    ax=None,
    cmap=None,
    adjust_clim: float = 1.0,
    clim=None,
    grp_lim: int = 10,
    show_colorbar: bool = True,
    skip_nan: bool = False,
):
    """Port of libtimeseries/image_continuous_array.m ('stream'/numeric-covariate raster).

    Only the 1D-x (time) branch -- the per-trial-x branch is `assert(0, ...)`
    (unimplemented) in the MATLAB source itself.

    grp_idx=None matches MATLAB's own default (`grp_idx = ones([size(array_resp,1) 1])`
    when not given) -- every trial in a single group, no group-boundary
    split lines. Needed for real usage: plot_combined_psth_raws's
    combine_raws=0 branch calls this without a grp_idx.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots()

    array_resp = np.asarray(array_resp, dtype=float)
    n_trial = array_resp.shape[0]
    if grp_idx is None:
        grp_idx = np.ones(n_trial, dtype=float)
    else:
        grp_idx = np.asarray(grp_idx, dtype=float).ravel()

    if cmap is None:
        ginfo = grp2coloridx(grp_idx, grp_lim)
        cmap = ginfo.cmap

    if skip_nan:
        row_mask = ~np.all(np.isnan(array_resp), axis=1) & ~np.isnan(grp_idx)
    else:
        row_mask = np.ones(n_trial, dtype=bool) & ~np.isnan(grp_idx)
    n_shown = int(np.count_nonzero(row_mask))

    extent = [x[0], x[-1], n_shown + 0.5, 0.5]
    # MATLAB's default colormap (imagesc/image()) is 'parula', not any of
    # matplotlib's built-ins -- see colors.get_parula_cmap.
    im = ax.imshow(
        array_resp[row_mask, :], aspect="auto", extent=extent, cmap=get_parula_cmap(), interpolation="nearest"
    )

    # group-boundary split lines
    valid_grp = grp_idx[~np.isnan(grp_idx)]
    i_grp_changed = np.flatnonzero(np.abs(np.diff(valid_grp)) > 0)
    if i_grp_changed.size <= grp_lim:
        for i in i_grp_changed:
            ax.axhline(i + 1.5, color="k", linewidth=0.5)
    ax.axvline(0, color="k", linestyle=":", linewidth=0.5)

    if adjust_clim and clim is None:
        vals = np.sort(array_resp[~np.isnan(array_resp)])
        if vals.size > 2:
            n = vals.size
            lo_idx = min(max(int(round(n * adjust_clim / 100)) - 1, 0), n - 1)
            hi_idx = min(max(int(round(n * (100 - adjust_clim) / 100)) - 1, 0), n - 1)
            lo, hi = vals[lo_idx], vals[hi_idx]
            if hi > lo:
                im.set_clim(lo, hi)
    elif clim is not None:
        im.set_clim(*clim)

    if show_colorbar:
        plt.colorbar(im, ax=ax, fraction=0.03, pad=0.02)

    ax.set_ylim(n_shown + 0.5, 0.5)
    ax.set_xlim(x[0], x[-1])
    ax.set_ylabel("Trial")
    ax.set_title(f"N={n_shown}/{n_trial}(-{n_trial - n_shown})")
    return ax, im


def plot_raster_array(x, array_resp, grp_idx, *, skip_nan: bool = False, ax=None, cmap=None, raster_size=None, grp_lim: int = 10):
    """Port of libtimeseries/plot_raster_array.m ('timestamp' dot raster)."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots()

    array_resp = np.asarray(array_resp, dtype=float)
    grp_idx = np.asarray(grp_idx, dtype=float).ravel()
    n_trial = array_resp.shape[0]

    if cmap is None:
        ginfo = grp2coloridx(grp_idx, grp_lim)
        cmap = ginfo.cmap

    est_n_trial = int(np.sum(~np.isnan(grp_idx) & np.any(~np.isnan(array_resp), axis=1)))
    if raster_size is not None:
        marker_size = raster_size
    elif est_n_trial > 1500:
        marker_size = 0.5
    elif est_n_trial > 500:
        marker_size = 1
    elif est_n_trial > 200:
        marker_size = 2
    elif est_n_trial > 100:
        marker_size = 3
    elif est_n_trial > 50:
        marker_size = 4
    elif est_n_trial > 25:
        marker_size = 5
    else:
        marker_size = 6

    n_resp = np.full(n_trial, np.nan)
    row_idx = 1
    for i_t in range(n_trial):
        row_all_nan = np.all(np.isnan(array_resp[i_t]))
        if row_all_nan or np.isnan(grp_idx[i_t]):
            n_resp[i_t] = np.nan
        else:
            n_resp[i_t] = np.nansum(array_resp[i_t])

        if skip_nan and np.isnan(n_resp[i_t]):
            continue

        resp_idx = np.flatnonzero(array_resp[i_t] > 0)
        if resp_idx.size and not np.isnan(grp_idx[i_t]):
            color = cmap[int(grp_idx[i_t]) - 1]
        else:
            color = "k"
        ax.plot(x[resp_idx], np.full(resp_idx.size, row_idx), ".", color=color, markersize=marker_size)
        row_idx += 1

    # plot_raster_array.m:80 calls draw_refs(0, 0, n_trial, ax) -- both the
    # x=0 vline and a y=n_trial hline boundary marker.
    ax.axvline(0, color="k", linestyle=":", linewidth=0.5)
    ax.axhline(n_trial, color="k", linestyle=":", linewidth=0.5)
    if row_idx > 1:
        ax.set_ylim(row_idx - 0.5, 0.5)
        ax.set_xlim(x[0], x[-1])
    ax.set_ylabel("Trial")
    n_nan = int(np.sum(np.isnan(n_resp)))
    ax.set_title(f"N={n_trial - n_nan}/{n_trial} (NaN={n_nan})")
    return ax


def mark_group_on_plot(ax, grp_idx, cmap, n_color: int):
    """Simplified port of libtimeseries/mark_group_on_plot.m: colored squares
    at the raster's right edge. Draws directly on `ax` (skip MATLAB's
    linked-overlay-axes machinery -- not needed in matplotlib). No-op for
    1 group, matching MATLAB.
    """
    if n_color <= 1:
        return

    grp_idx = np.asarray(grp_idx, dtype=float).ravel()
    n_trial = grp_idx.size
    xl = ax.get_xlim()
    x_off = xl[0] + (xl[1] - xl[0]) * 1.015
    trial_idx = np.arange(1, n_trial + 1)

    for i_g in range(1, n_color + 1):
        mask = grp_idx == i_g
        if not np.any(mask):
            continue
        ax.scatter(
            np.full(int(np.count_nonzero(mask)), x_off),
            trial_idx[mask],
            s=18,
            color=cmap[i_g - 1],
            marker="s",
            clip_on=False,
        )
    ax.set_xlim(xl)


def compute_events_on_psth(events, trigger, grpid, event_header):
    """Port of libtimeseries/compute_events_on_psth.m: per-group median event
    timing (seconds), plus a per-event skip flag if the event always
    coincides with the trigger.

    events : array [nTrial, nEvent] (ms, absolute session time)
    trigger : array [nTrial]
    grpid : array [nTrial], 1-based float group id (NaN excluded)

    Returns
    -------
    med_events : dict {group_id (int) -> array [nEvent]} median times (s)
    skip_events : array [nEvent] bool
    """
    events = np.asarray(events, dtype=float)
    if events.ndim == 1:
        events = events[:, None]
    trigger = np.asarray(trigger, dtype=float).ravel()
    grpid = np.asarray(grpid, dtype=float).ravel()

    aligned = events - trigger[:, None]
    skip_events = np.all(aligned == 0, axis=0)

    valid = ~np.isnan(grpid)
    med_events = {}
    for g in np.unique(grpid[valid]):
        with np.errstate(invalid="ignore"):
            med_events[int(g)] = np.nanmedian(aligned[grpid == g], axis=0) / 1000.0

    return med_events, skip_events


def plot_events_on_psth(ax, events, trigger, grpid, event_header, color_grp=None):
    """Port of libtimeseries/plot_events_on_psth.m (+ plot_event_on_psth_table.m):
    one vertical line per (group, event), colored by event column, or by
    group (row of `color_grp`, [nG, 3]) when `color_grp` is given."""
    if events is None or np.asarray(events).size == 0:
        return

    med_events, skip_events = compute_events_on_psth(events, trigger, grpid, event_header)
    if color_grp is not None:
        color_grp = np.atleast_2d(np.asarray(color_grp, dtype=float))
        if color_grp.shape[0] < len(med_events):
            raise AssertionError(f"# in color_grp ({color_grp.shape[0]}) should be no less than the # of groups ({len(med_events)})")
    for i_e, header in enumerate(event_header):
        if skip_events[i_e]:
            continue
        for i_row, (g, med) in enumerate(med_events.items()):
            color = color_grp[i_row] if color_grp is not None else _EVENT_COLORS[i_e % len(_EVENT_COLORS)]
            ax.axvline(med[i_e], color=color, linewidth=0.8, label=None)


def plot_events_on_raster(ax, events, trigger, grpid, idx_trials, event_header):
    """Port of libtimeseries/plot_events_on_raster.m: per-trial event markers
    on the raster, colored/shaped by event column, in the same trial row
    order as the raster (idx_trials)."""
    if events is None or np.asarray(events).size == 0:
        return

    events = np.asarray(events, dtype=float)
    if events.ndim == 1:
        events = events[:, None]
    trigger = np.asarray(trigger, dtype=float).ravel()
    grpid = np.asarray(grpid, dtype=float).ravel()
    aligned = events - trigger[:, None]

    # NOTE: assumes the raster wasn't drawn with skip_nan=True (which
    # compacts out invalid rows, shifting row positions) -- not exercised
    # by the current demo (event overlays are only used with 'stream',
    # which never compacts rows), but would need matching compaction logic
    # here if combined with a skip_nan=True 'timestamp' raster.
    n_trial = grpid.size
    row_of_trial = np.full(n_trial, np.nan)
    row_of_trial[idx_trials] = np.arange(1, n_trial + 1)
    # NaN-grp trials aren't drawn as rows. (Fixed 2026-12: this used to index
    # row_of_trial by sorted *position* instead of trial number, hiding the
    # wrong trial's markers; caught by test_round6's MATLAB comparison.)
    row_of_trial[idx_trials[np.isnan(grpid[idx_trials])]] = np.nan

    msize = 2 if n_trial > 200 else 3
    for i_e in range(events.shape[1]):
        color = _EVENT_COLORS[i_e % len(_EVENT_COLORS)]
        marker = _EVENT_MARKERS[i_e % len(_EVENT_MARKERS)]
        y = row_of_trial
        x = aligned[:, i_e] / 1000.0
        valid = ~np.isnan(y)
        ax.plot(x[valid], y[valid], marker, color=color, markersize=msize, linestyle="none")


def plot_events(ax, events, trigger, grp=None, events_header=None):
    """Port of libtimeseries/plot_events.m: add event markers to existing
    raster/psth axes.

    ax : one axes or a list. An axes whose gid is 'psth' gets per-group
        median event lines (plot_events_on_psth); any other axes is treated
        as a raster (plot_events_on_raster), as in MATLAB, where the axes
        Tag decides. Set it with `ax.set_gid('psth')`.
    events : [nTrial, nEvent] ms, or a dict {name: [nTrial]} (MATLAB's
        struct/table input; the keys become the header).
    grp : [nTrial] or [nTrial, k]; raster rows are sorted by grp columns
        then trial number (MATLAB `sortrows([grp (1:n)'])`, NaN last).
        Default all ones.
    events_header : required for array input. MATLAB errors without it
        ("event header should exist unless event is struct or table"),
        and so does this port.

    Returns the per-group median event times (s) from the last psth axes
    (MATLAB's extra `m_sEvents` output), or None if there was none.
    """
    if isinstance(events, dict):
        if events_header is None:
            events_header = list(events)
        events = np.column_stack([np.asarray(events[k], dtype=float).ravel() for k in events_header])
    elif events_header is None:
        raise ValueError("event header should exist unless event is struct or table")
    events = np.asarray(events, dtype=float)
    if events.ndim == 1:
        events = events[:, None]
    if events.shape[1] != len(events_header):
        raise ValueError("event size ~= event header size")
    trigger = np.asarray(trigger, dtype=float).ravel()
    n = trigger.size
    grp = np.ones(n) if grp is None else np.asarray(grp, dtype=float)
    grp2 = grp.reshape(n, -1)

    # MATLAB plot_events_on_raster: grp(isnan(trigger)) = NaN; colour group =
    # first grp column with < 10 unique values.
    grp2 = grp2.copy()
    grp2[np.isnan(trigger), :] = np.nan
    grpid = np.ones(n)
    for c in range(grp2.shape[1]):
        u = np.unique(grp2[~np.isnan(grp2[:, c]), c])
        if u.size < 10:
            grpid = np.where(np.isnan(grp2[:, c]), np.nan, np.searchsorted(u, grp2[:, c]) + 1.0)
            break
    keys = [np.arange(n)] + [np.where(np.isnan(grp2[:, c]), np.inf, grp2[:, c]) for c in range(grp2.shape[1] - 1, -1, -1)]
    idx_trials = np.lexsort(keys)

    med = None
    axes = ax if isinstance(ax, (list, tuple, np.ndarray)) else [ax]
    for a in axes:
        if a.get_gid() == "psth":
            plot_events_on_psth(a, events, trigger, grpid, events_header)
            med, _ = compute_events_on_psth(events, trigger, grpid, events_header)
        else:
            plot_events_on_raster(a, events, trigger, grpid, idx_trials, events_header)
    return med


def draw_refs(b_diag, x_ref=None, y_ref=None, ax=None):
    """Port of libutil/draw_refs.m: draw vertical/horizontal reference
    lines (and optionally a diagonal). Only `b_diag in (0, 1)` are
    implemented -- `b_diag=2` (the +/- diagonal variant) has no real
    caller found in this port. `x_ref`/`y_ref` of None matches MATLAB's
    "argument not given" (draws a single reference line at 0); an array
    containing only NaN matches MATLAB's `all(isnan(x_ref))` (draws no
    line at all) -- these are different from each other, same as real
    MATLAB.
    """
    import matplotlib.pyplot as plt

    ax = ax or plt.gca()
    xl, yl = ax.get_xlim(), ax.get_ylim()

    if b_diag == 1:
        lo = min(xl[0], yl[0])
        hi = max(xl[1], yl[1])
        ax.plot([lo, hi], [lo, hi], color="k")
    elif b_diag not in (0,):
        raise NotImplementedError("draw_refs: only b_diag in (0, 1) is implemented")

    if x_ref is None:
        ax.axvline(0, color="k")
    else:
        x_ref = np.atleast_1d(np.asarray(x_ref, dtype=float))
        if not np.all(np.isnan(x_ref)):
            for xv in x_ref:
                if not np.isnan(xv):
                    ax.axvline(xv, color="k")

    if y_ref is None:
        ax.axhline(0, color="k")
    else:
        y_ref = np.atleast_1d(np.asarray(y_ref, dtype=float))
        if not np.all(np.isnan(y_ref)):
            for yv in y_ref:
                if not np.isnan(yv):
                    ax.axhline(yv, color="k")

    ax.set_xlim(xl)
    ax.set_ylim(yl)
    return ax


def shade_plot(ax, tws, py=(0.9, 1.0), cmap=None):
    """Port of libutil/shade_plot.m: shade time window(s) on `ax`."""
    tws = np.atleast_2d(np.asarray(tws, dtype=float))
    n_win = tws.shape[0]
    if cmap is None:
        if n_win == 1:
            cmap = np.array([[0.8, 0.8, 0.8]])
        else:
            import matplotlib.pyplot as plt

            # MATLAB's hsv(n) spaces hues over [0, 1) -- endpoint=False,
            # since hue 0 and hue 1 are the same color (red) on the wheel.
            hues = np.linspace(0, 1, n_win, endpoint=False)
            cmap = (plt.get_cmap("hsv")(hues)[:, :3] + 4) / 5

    yl = ax.get_ylim()
    for i in range(n_win):
        tw = tws[i]
        ax.axvspan(tw[0], tw[1], ymin=py[0], ymax=py[1], color=cmap[i], zorder=0, linewidth=0)
        if tw.size == 4:
            ax.axvspan(tw[2], tw[3], ymin=py[0], ymax=py[1], color=cmap[i], zorder=0, linewidth=0)
    ax.set_ylim(yl)
    return ax


def plot_psma(
    psth: Psth,
    *,
    eb_type: str = "patch",
    cmap=None,
    ax=None,
    event=None,
    event_header=None,
    trigger=None,
    base_lim=None,
    grp_xlim=None,
    valid_x_crit: float = 0.5,
    show_legend: bool = True,
    legend_gnum: bool = False,
    subsample_x: int = 1,
    set_lim: int = 1,
    mark_diff: bool = True,
    y_sigmark: float | None = None,
    marker_size: float = 2.5,
    sig_crit: float = 0.05,
    tag_grp: bool = False,
    auto_filter_x: bool = True,
    color_event_by_grp: bool = False,
):
    """Port of libtimeseries/plot_psma.m: mean +/- SEM per group.

    `auto_filter_x` (default on, like MATLAB) plots only time points with a
    finite mean/sem and numel > n_grp*valid_x_crit; off plots every point
    (gaps then come only from NaNs). `color_event_by_grp` colours event lines
    by group (cmap) instead of by event. The legend uses
    `psth.ginfo.unq_grp_label` when the psth has it, like MATLAB, and the
    group number otherwise.

    `tag_grp` (plot_psma.m:125-127): tag each group's artists 'G<i>' -- set as
    the matplotlib gid, the stand-in for MATLAB's graphics 'tag'.

    `mark_diff` (real MATLAB default: on) draws pDiff/pBaseDiff
    significance markers -- gray filled squares along the bottom of the
    axes for timepoints where `psth.pDiff < sig_crit` (between-group
    difference), and per-group colored filled squares staggered just
    above that for timepoints where `psth.pBaseDiff[i_g] < sig_crit`
    (difference from baseline). Both are all-NaN unless the `psth` was
    built with `compute_avggrp(..., test_diff=True)` -- `any(~isnan(...))`
    is False in that case, so this is a silent no-op, matching real
    MATLAB's own `if mark_diff && any(~isnan(psth.pDiff))` guard.

    `p2`-based text annotation ("P_time=...") is NOT ported -- `psth.p2`
    is always `None`/NaN in this port (`test_timediff`/3-way `anovan` is
    out of scope, see `compute_avggrp`'s docstring), so real MATLAB's own
    `any(~isnan(psth.p2))` guard would never fire here either.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots()
    if psth is None or psth.gname is None or len(psth.gname) == 0:
        return ax

    n_color = psth.mean.shape[0]
    cmap = psth.cmap if cmap is None else np.asarray(cmap)
    x = psth.x
    mean_rate = psth.mean.copy()

    if base_lim is not None:
        lo, hi = base_lim
        b_win = (x >= lo) & (x < hi)
        with np.errstate(invalid="ignore"):
            base_rate = np.nanmean(mean_rate[:, b_win], axis=1)
        mean_rate = mean_rate - base_rate[:, None]

    resample_mask = np.zeros(x.size, dtype=bool)
    resample_mask[::subsample_x] = True

    # plot_psma.m:196-201: group labels from ginfo if possible
    glabel = None
    if psth.ginfo is not None:
        from .psth_ops import _ginfo_field

        lab = _ginfo_field(psth.ginfo, "unq_grp_label")
        if lab is not None:
            glabel = [str(v) for v in np.atleast_1d(lab).ravel()]
            if len(glabel) < len(psth.gname):
                raise AssertionError("ginfo label and data does not match")
    if glabel is None:
        glabel = [_num2str(g) for g in psth.gname]

    handles = {}
    for i_g in psth.idx_sorted_by_num:
        i0 = int(i_g) - 1
        if auto_filter_x:
            is_valid = ~np.isnan(mean_rate[i0]) & ~np.isnan(psth.sem[i0])
            is_valid &= psth.numel[i0] > psth.n_grp[i0] * valid_x_crit
        else:
            is_valid = np.ones(x.size, dtype=bool)
        if grp_xlim is not None:
            lo_g, hi_g = grp_xlim[i0]
            is_valid &= (x >= lo_g) & (x < hi_g)
        is_valid &= resample_mask
        if not np.any(is_valid):
            continue

        color = cmap[i0]
        xv, mv, sv = x[is_valid], mean_rate[i0, is_valid], psth.sem[i0, is_valid]
        # plot_psma.m:124 -> draw_errorbar.m (libpopulation/xy_plots.py port)
        before = set(map(id, ax.get_children())) if tag_grp else None
        line = draw_errorbar(xv, mv, sv, color, eb_type, ax)
        if tag_grp:
            for art in ax.get_children():
                if id(art) not in before:
                    art.set_gid(f"G{int(i_g)}")
        handles[int(i_g)] = (line, glabel[i0])

    xl, yl = get_plot_range(psth)
    if set_lim in (1, 2):
        ax.set_xlim(xl)
        if set_lim == 1:
            cur_yl = ax.get_ylim()
            yl = (min(yl[0], cur_yl[0]), max(yl[1], cur_yl[1]))
        ax.set_ylim(yl)

    # mark test difference between groups / vs. baseline
    yl = ax.get_ylim()
    y_mark = yl[0] if y_sigmark is None else y_sigmark
    if mark_diff and psth.pDiff is not None and np.any(~np.isnan(psth.pDiff)):
        sig_x = x[psth.pDiff < sig_crit]
        if sig_x.size:
            ax.plot(sig_x, np.full(sig_x.size, y_mark), "s", color=(0.5, 0.5, 0.5),
                     markersize=marker_size, markerfacecolor=(0.5, 0.5, 0.5))
    if mark_diff and psth.pBaseDiff is not None and np.any(~np.isnan(psth.pBaseDiff)):
        for i_g in range(n_color):
            sig_x = x[psth.pBaseDiff[i_g] < sig_crit]
            if sig_x.size:
                y_g = y_mark + (i_g + 1) * (yl[1] - yl[0]) * 0.03
                ax.plot(sig_x, np.full(sig_x.size, y_g), "s", color=cmap[i_g],
                         markersize=marker_size, markerfacecolor=cmap[i_g])

    # plot_timecourse.m's orchestrator draws this via draw_refs(0, 0, NaN,
    # ax_psth) -- x_ref=0 (vline, below) but y_ref=NaN, which draw_refs.m's
    # own is_arg('y_ref') && all(isnan(y_ref)) branch explicitly skips. No
    # hline is ever drawn here in real MATLAB; don't add one back.
    ax.axvline(0, color="k", linestyle=":", linewidth=0.5)

    if event is not None and event_header is not None and trigger is not None:
        # single-session: caller supplies raw event/trigger arrays directly.
        plot_events_on_psth(ax, event, trigger, psth.grpid, event_header)
    elif event_header is not None and psth.event is not None:
        # population-level (plot_mpsths etc.): psth.event already holds
        # per-group median times (seconds) -- matches plot_psma.m's own
        # `events = psth.event(:, event_header); ... zeros(nG,1), (1:nG)'`
        # (there's no single "trigger" once psths have been averaged).
        cols = [event_header] if isinstance(event_header, str) else list(event_header)
        cols = [c for c in cols if c in psth.event]
        if cols:
            events_ms = np.column_stack([psth.event[c] * 1000.0 for c in cols])
            n_g = events_ms.shape[0]
            plot_events_on_psth(ax, events_ms, np.zeros(n_g), np.arange(1, n_g + 1), cols,
                                color_grp=cmap if color_event_by_grp else None)

    if show_legend and n_color > 1 and handles:
        # plot_psma.m:233-246 fills cL{iG} by group index, so the legend is
        # in group order (not the idx_sorted_by_num drawing order)
        order = sorted(handles)
        lines = [handles[i][0] for i in order]
        if legend_gnum:
            gnumel = psth.gnumel
            labels = [f"{handles[i][1]}(n={int(gnumel[i - 1])})" for i in order]
        else:
            labels = [handles[i][1] for i in order]
        ax.legend(lines, labels, fontsize=7, loc="best")

    return ax


def _num2str(v):
    """MATLAB num2str for a scalar group name (1 -> '1', 0.5 -> '0.5')."""
    v = float(v)
    if np.isnan(v):
        return "NaN"
    return str(int(v)) if v == int(v) else f"{v:.5g}"  # num2str(pi) = 3.1416


def _sort_trial_order(grp, trigger):
    """Row order for the raster: mirrors MATLAB's sortrows([grp (1:n_trial)']),
    grp's columns taking priority left-to-right, NaN sorted last."""
    grp = np.asarray(grp, dtype=float)
    if grp.ndim == 1:
        grp = grp[:, None]
    n_trial = grp.shape[0]
    keys = [np.arange(n_trial)]
    for c in range(grp.shape[1] - 1, -1, -1):
        col = grp[:, c]
        keys.append(np.where(np.isnan(col), np.inf, col))
    return np.lexsort(keys)


# plot_timecourse.m options (lines 78-123) that have no Python equivalent yet.
# Passing any of them raises instead of being silently ignored.
_UNPORTED_PLOT_TIMECOURSE_OPTIONS = (
    "bPlotRawCh", "estimator", "psth_type", "hist_bin", "errbar_crit", "psth_legend",
    "show_legend", "adj_xl", "parent_panel", "split_v", "lick", "legend_gnum",
    "base_rsp", "raster_size", "convert", "set_lim", "show_colorbar", "event_ts",
    "b_valid", "test_timediff",
)


def _check_plot_timecourse_options(unported, plot_type, event_on_raster, errbar_type):
    """Raise for any MATLAB option or option value plot_timecourse does not implement,
    so a caller never gets a plot that quietly ignores what it asked for."""
    for name in unported:
        if name in _UNPORTED_PLOT_TIMECOURSE_OPTIONS:
            raise NotImplementedError(
                f"plot_timecourse: MATLAB option {name!r} is not ported (see PORTING_STATUS.md)")
        raise TypeError(f"plot_timecourse() got an unexpected keyword argument {name!r}")
    if plot_type in ("raster", "psth"):
        raise NotImplementedError(f"plot_timecourse: plot_type={plot_type!r} is not ported ('both'/'none' only)")
    if plot_type not in ("both", "none"):
        raise ValueError(f"Unknown plot_type: {plot_type}")
    if event_on_raster == "line":
        raise NotImplementedError(
            "plot_timecourse: event_on_raster='line' (plot_line_events_on_raster.m) is not ported; use 'dot'")
    if event_on_raster != "dot":
        raise ValueError(f"Unknown event_on_raster: {event_on_raster}")
    if errbar_type not in ("patch", "patch_tp", "line", "bar", "none"):
        raise ValueError(f"Unknown errbar_type: {errbar_type}")


def plot_timecourse(
    data_type,
    ts_resp,
    trigger,
    trial_start,
    trial_end,
    grp=None,
    *,
    win_len=100,
    errbar_type: str = "patch",
    adjust_clim: float = 1.0,
    clim=None,
    cmap=None,
    event=None,
    event_header=None,
    event_on_raster: str = "dot",
    quant_win=None,
    plot_type: str = "both",
    grp_lim: int = 10,
    valid_x_crit: float = 0.5,
    resample_bin: int = 10,
    base_sub_win=None,
    distance_edge=None,
    ax_raster=None,
    ax_psth=None,
    test_diff: bool = False,
    test_type: str = "nonpar",
    btw_grp_test: str = "unpaired",
    x_base=(-1.0, 0.0),
    mark_diff: bool = True,
    test_bin: int = 10,
    roc=0,
    roc_base_grpid=None,
    FDR=None,
    use_this_psth=None,
    grp_xlim=None,
    **unported,
):
    """Port of libtimeseries/plot_timecourse.m (non-MD single-channel raster+PSTH).

    `grp_xlim` ([n_grp, 2]) is passed to plot_psma, which clips each
    group's PSTH trace to its own x window (plot_timecourse.m:225).

    `use_this_psth` (plot_timecourse.m:146-171, 292-311): plot an already
    computed trial structure -- an object with `x`, `rate_rsp` [trial, time]
    and a numeric `grp` -- instead of computing rates from `ts_resp`
    (ignored, like trigger/trial_start/trial_end, which become zeros). Only
    the `rate_rsp` form is ported; MATLAB's `array_rsp` form (timestamp data,
    recomputed through compute_rate) raises.

    `test_bin` (samples between tested timepoints, before `resample_bin`
    downsampling) defaults to 10 like plot_timecourse.m:84. MATLAB always
    passes it to compute_avggrp, so compute_avggrp's own 0.1 s fallback is
    never used from here (validated against MATLAB, ref_testdiff.mat).

    `roc` (1: compute psth.roc via auROC; 2: also overlay it on the PSTH
    panel on a second y-axis, MATLAB's superimpose_axes), `roc_base_grpid`
    and `FDR` (Benjamini-Hochberg on pDiff/pBaseDiff) are forwarded to
    compute_avggrp like plot_timecourse.m:316-319.

    `test_diff`/`test_type`/`btw_grp_test`/`x_base` are forwarded to
    `compute_avggrp` (now ported, see its own docstring for exactly what
    that covers -- signrank/ranksum/kruskalwallis/friedman nonpar,
    ttest/ttest2/anova1 par); `mark_diff` controls whether `plot_psma`
    draws the resulting pDiff/pBaseDiff significance markers.

    Still not ported (see CLAUDE.md): `roc`/auROC, `test_timediff`/3-way
    `anovan`, FDR correction, table-based `grp`, `'stream_2D'`/
    `'stream_lineplot'` plotting, `psth_type='hist'`, the `'lick'` raster
    overlay.
    """
    import matplotlib.pyplot as plt

    _check_plot_timecourse_options(unported, plot_type, event_on_raster, errbar_type)
    if isinstance(event_header, str):  # MATLAB accepts a char or a cellstr
        event_header = [event_header]

    if use_this_psth is not None:
        rr = getattr(use_this_psth, "rate_rsp", None)
        if rr is None or np.size(rr) == 0:
            if getattr(use_this_psth, "array_rsp", None) is not None:
                raise NotImplementedError("plot_timecourse: use_this_psth with array_rsp (timestamp) is not ported")
            raise ValueError("use_this_psth should have fields x, rate_rsp and grp")
        grp = np.asarray(use_this_psth.grp, dtype=float)
        n_ut = grp.shape[0]
        rr = np.asarray(rr, dtype=float)
        if rr.shape[0] != n_ut:
            raise ValueError(f"# of rows (trial) in rate_rsp ({rr.shape[0]}) should match with that of grp ({n_ut})")
        # dummy timing (MATLAB: zeros, so already-aligned events stay put)
        trigger = trial_start = trial_end = np.zeros(n_ut)

    trigger = np.asarray(trigger, dtype=float).ravel()
    n_trial = trigger.size

    if grp is None:
        grp = np.ones(n_trial)
    grp = np.asarray(grp, dtype=float)
    if grp.ndim == 1:
        grp = grp[:, None]

    # nullify grp for trials with invalid trigger/trial windows -- matches
    # the caller contract documented on compute_avggrp.m/compute_avggrp.py
    trial_start_arr = np.asarray(trial_start, dtype=float).ravel()
    trial_end_arr = np.asarray(trial_end, dtype=float).ravel()
    b_valid = ~np.isnan(trigger)
    if trial_start_arr.size > 1:
        b_valid &= ~np.isnan(trial_start_arr)
    if trial_end_arr.size > 1:
        b_valid &= ~np.isnan(trial_end_arr)
    grp[~b_valid, :] = np.nan

    if use_this_psth is not None:
        x = np.asarray(use_this_psth.x, dtype=float).ravel()
        rate_rsp = np.asarray(use_this_psth.rate_rsp, dtype=float)
        array_rsp = rate_rsp
        if base_sub_win is not None and np.size(base_sub_win) == 2:
            bw = np.asarray(base_sub_win, dtype=float).ravel()
            base_rate = np.mean(array_rsp[:, (x >= bw[0]) & (x < bw[1])], axis=1)
            rate_rsp = rate_rsp - base_rate[:, None]
    else:
        x, rate_rsp, array_rsp, _base_rate = compute_rate(
            data_type,
            ts_resp,
            trigger,
            trial_start,
            trial_end,
            win_len=win_len,
            base_sub_win=base_sub_win,
            distance_edge=distance_edge,
        )

    psth = compute_avggrp(
        x, rate_rsp, grp, grp_lim=grp_lim, valid_x_crit=valid_x_crit, resample_bin=resample_bin,
        test_diff=test_diff, test_type=test_type, btw_grp_test=btw_grp_test, x_base=x_base,
        test_bin=test_bin, roc=bool(roc), roc_base_grpid=roc_base_grpid, FDR=FDR,
    )
    psth.array_rsp = array_rsp
    if isinstance(data_type, str) and data_type == "timestamp":
        psth.win_len = win_len

    # compute (but don't necessarily plot yet) event info, matching
    # plot_timecourse.m's `psth.event = m_sEvents` -- done before the
    # plot_type='none' early return, same as the MATLAB source.
    if event is not None and event_header is not None:
        med_events, _skip = compute_events_on_psth(event, trigger, psth.grpid, event_header)
        sorted_groups = sorted(med_events)
        psth.event = {
            name: np.array([med_events[g][i] for g in sorted_groups]) for i, name in enumerate(event_header)
        }

    if cmap is None:
        cmap = psth.cmap

    idx_trials = _sort_trial_order(grp, trigger)

    quant_res = None
    if plot_type == "none":
        axes = None
    else:
        if ax_raster is None or ax_psth is None:
            fig, (ax_raster, ax_psth) = plt.subplots(
                2, 1, figsize=(6, 6),
                gridspec_kw={"height_ratios": [0.5, 0.5] if roc == 2 else [0.7, 0.3]},  # MATLAB split_v
            )

        if not isinstance(data_type, str):
            # numeric (covariate-binning) data_type never populates array_rsp
            # (matches compute_rate.m); the raster shows rate_rsp instead.
            image_continuous_array(
                x, rate_rsp[idx_trials, :], psth.grpid[idx_trials], ax=ax_raster, cmap=cmap,
                adjust_clim=adjust_clim, clim=clim, grp_lim=grp_lim, skip_nan=True,
            )
        elif data_type == "timestamp":
            plot_raster_array(
                x, array_rsp[idx_trials, :], psth.grpid[idx_trials], ax=ax_raster, cmap=cmap,
                grp_lim=grp_lim, skip_nan=True,
            )
        elif data_type == "stream":
            image_continuous_array(
                x, array_rsp[idx_trials, :], psth.grpid[idx_trials], ax=ax_raster, cmap=cmap,
                adjust_clim=adjust_clim, clim=clim, grp_lim=grp_lim,
            )
        else:
            raise NotImplementedError(f"plot_timecourse: data_type={data_type!r} plotting not ported")

        mark_group_on_plot(ax_raster, psth.grpid[idx_trials], cmap, psth.n_color)

        plot_psma(
            psth, eb_type=errbar_type, cmap=cmap, ax=ax_psth, event=event, event_header=event_header,
            trigger=trigger, mark_diff=mark_diff, grp_xlim=grp_xlim,
        )

        if event is not None and event_header is not None:
            plot_events_on_psth(ax_psth, event, trigger, psth.grpid, event_header)
            if event_on_raster == "dot":
                plot_events_on_raster(ax_raster, event, trigger, psth.grpid, idx_trials, event_header)

        if roc == 2:
            # plot_timecourse.m:572-581: auROC per group on a superimposed axis
            ax_roc = ax_psth.twinx()
            for i_g in range(psth.roc.shape[0]):
                ax_roc.plot(psth.x, psth.roc[i_g], color=cmap[i_g])
            ax_roc.set_yticks([0, 0.5, 1])
            ax_roc.set_ylabel("auROC")
            ax_roc.plot([np.nanmin(psth.x), np.nanmax(psth.x)], [0.5, 0.5], color="k", linestyle=":")

        if quant_win is not None:
            quant_win = np.atleast_2d(np.asarray(quant_win, dtype=float))
            shade_plot(ax_psth, quant_win, (0.9, 1.0))
            quant_res = np.column_stack(
                [
                    conv2rate(data_type, ts_resp, trigger + np.round(qw[0] * 1000), trigger + np.round(qw[1] * 1000))
                    for qw in quant_win
                ]
            )

        axes = (ax_raster, ax_psth)

    return PlotTimecourseResult(axes=axes, psth=psth, quant_res=quant_res)


def plot_mtimecourses(
    ms_time, trigger, start_time, end_time, grp, *data_streams,
    event=None, event_header=None, n_row: int | None = None, n_col: int | None = None,
    titles: list | None = None, y_labels: list | None = None, n_per_plot: int = 1,
    large_scale: bool = False, **timecourse_kwargs,
):
    """Port of libtimeseries/plot_mtimecourses.m: one `plot_timecourse`
    call per data stream, laid out in an `n_row` x `n_col` grid, one
    matplotlib figure per page once the grid fills -- same auto-pagination
    treatment as `population.py:plot_mpsths_table`'s port of the real
    `setpanel`/`gnp` mechanism, not a literal port of the `panel`-toolbox
    layout code itself.

    Not ported (unexercised by this module's one real caller,
    `plot_neuron_psths`/`demo_analyse_state_space.m`): `xdist` (fixed-
    window mode), the outside-legend `split_v` cosmetic space reservation, and
    all of the axis-tick/margin cosmetic cleanup real MATLAB does via
    `reduce_axis_tick`/`atitle`/manual `set(...)` calls -- matplotlib's
    default spacing is used instead, same "MATLAB figure/axis-layout
    cosmetics" exclusion precedent as elsewhere in this project.

    `large_scale` (MATLAB option; plot_neuron_psths sets it): panels are
    filled column by column, as MATLAB's setpanel/gnp does; otherwise row
    by row, as MATLAB's pp(iR, iC) loop does.

    `n_per_plot` (MATLAB plot_mtimecourses.m:143-151, "only works when
    large_scale = 1" -- ignored otherwise, as in MATLAB): every `n_per_plot`
    consecutive streams share one panel -- the later ones are drawn into the
    previous stream's raster/psth axes, with the same colors (MATLAB's own
    demo comment: "need to implement different colors").

    `ms_time` doubles as real MATLAB's stream-vs-timestamp dispatch
    signal: a stream is any data stream whose length equals `len(ms_time)`
    -- passing the literal string `'timestamp'` (as `plot_neuron_psths`
    does) forces every stream down the timestamp branch, replicating real
    MATLAB's `numel(cV{iV}) == numel(ms_time)` check where `numel('timestamp')`
    (9) is never going to coincidentally match a real spike-count or
    sample-count array.

    Returns `(axes, tot_psth)`: `axes` is a `[2, n_stream]` object array
    (row 0 = raster axes, row 1 = psth axes, matching `plot_timecourse`'s
    own `(ax_raster, ax_psth)` pair), `tot_psth` is a `[n_stream]` list of
    each stream's `Psth`.
    """
    import matplotlib.pyplot as plt

    n_v = len(data_streams)
    if n_row is None and n_col is None:
        n_row, n_col = {
            **{n: (2, 2) for n in range(1, 5)},
            **{n: (2, 3) for n in range(5, 7)},
            **{n: (3, 3) for n in range(7, 10)},
            **{n: (3, 4) for n in range(10, 13)},
            **{n: (3, 5) for n in range(13, 16)},
            **{n: (4, 5) for n in range(16, 21)},
        }[n_v]
    elif n_row is None:
        n_row = -(-n_v // n_col)
    elif n_col is None:
        n_col = -(-n_v // n_row)

    n_per_plot = max(int(n_per_plot), 1) if large_scale else 1
    page_size = n_row * n_col * n_per_plot
    axes = np.full((2, n_v), None, dtype=object)
    tot_psth: list = [None] * n_v

    is_stream_len = len(ms_time) if hasattr(ms_time, "__len__") and not isinstance(ms_time, str) else None

    for page_start in range(0, n_v, page_size):
        streams_page = data_streams[page_start : page_start + page_size]
        fig, grid = plt.subplots(
            2 * n_row, n_col, figsize=(3.6 * n_col, 3.2 * n_row), squeeze=False,
        )

        for j, stream in enumerate(streams_page):
            i_v = page_start + j
            slot = j // n_per_plot
            if large_scale:
                i_c, i_r = divmod(slot, n_row)
            else:
                i_r, i_c = divmod(slot, n_col)
            ax_raster = grid[2 * i_r, i_c]
            ax_psth = grid[2 * i_r + 1, i_c]

            if is_stream_len is not None and len(stream) == is_stream_len:
                data_type = "stream"
                win_len = timecourse_kwargs.pop("win_len", 100) if "win_len" not in timecourse_kwargs else timecourse_kwargs["win_len"]
            else:
                data_type = "timestamp"
                win_len = 100 if titles is None else 200

            result = plot_timecourse(
                data_type, stream, trigger, start_time, end_time, grp,
                win_len=win_len, event=event, event_header=event_header,
                ax_raster=ax_raster, ax_psth=ax_psth,
                **{k: v for k, v in timecourse_kwargs.items() if k != "win_len"},
            )
            axes[0, i_v] = ax_raster
            axes[1, i_v] = ax_psth
            tot_psth[i_v] = result.psth

            if titles is not None:
                ax_raster.set_title(titles[i_v])
            if y_labels is not None:
                ax_psth.set_ylabel(y_labels[i_v])

        for ax_unused in grid.ravel():
            if not ax_unused.has_data():
                ax_unused.axis("off")
        fig.tight_layout()

    return axes, tot_psth


def plot_neuron_psths(motor_time, c_neurons, ab, st, ed, grp, *, unit_name=None, event=None, event_header=None,
                       n_row: int = 3, n_col: int = 4, **kwargs):
    """Port of libtimeseries/plot_neuron_psths.m: plot psths and run a
    population-clustering analysis for a single-session multi-unit
    dataset (e.g. Neuropixels/2-photon). `n_per_plot` is passed through to
    plot_mtimecourses (several neurons per panel). `save_fpath` (per-panel
    file export) isn't ported.

    Returns `(axes, avg_psths, pop_psths)`: `avg_psths` is the combined
    `plot_mpsths` result across all units (`homogenize=False`, matching
    real MATLAB), `pop_psths` is `{unit_name: Psth}`.
    """
    from .population import plot_mpsths

    if unit_name is None:
        unit_name = [f"N{i + 1}" for i in range(len(c_neurons))]

    axes, tot_psth = plot_mtimecourses(
        motor_time, ab, st, ed, grp, *c_neurons,
        event=event, event_header=event_header, n_row=n_row, n_col=n_col, titles=unit_name, large_scale=True,
        **kwargs,
    )

    pop_psths = dict(zip(unit_name, tot_psth))

    import matplotlib.pyplot as plt

    from .population import plot_mpsths

    _fig, ax = plt.subplots()
    avg_psths, _psths_out = plot_mpsths(pop_psths, homogenize=False, ax=ax)

    return axes, avg_psths, pop_psths
