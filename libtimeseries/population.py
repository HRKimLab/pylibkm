# Multi-session/population plotting -- port of plot_mpsths.m and
# plot_mpsth_xneuron.m, plus their hard dependencies (homogenize_psths.m,
# sort_psth_structs.m/str2unitkey5.m, adjust_psth_range.m,
# get_mpsths_events.m, plot_continuous_array.m, set_mpsth_titles.m). See
# CLAUDE.md for what's intentionally not ported from this category.
import dataclasses
import re
import warnings
from collections import Counter

import numpy as np

from .avggrp import Psth, compute_avggrp
from .colors import get_cmap
from .grouping import grp2coloridx
from .plot_timecourse import get_plot_range, image_continuous_array, mark_group_on_plot, plot_events_on_psth, plot_psma

# --- str2unitkey5.m ----------------------------------------------------

_UK5_FP = re.compile(r"^m(\d+)s(\d+)r(\d+)_FP(\d+)_(\d+)")
_UK5_TT = re.compile(r"^m(\d+)s(\d+)r(\d+)_TT(\d+)_(\d+)")
_UK5_N = re.compile(r"^m(\d+)s(\d+)r(\d+)_N(\d+)")
_UK5_MSRSEU_FULL = re.compile(r"^m[0-9]+s[0-9]+r[0-9]+e[0-9]+u[0-9]+$")
_UK5_MSRSEU = re.compile(r"^m(\d+)s(\d+)r(\d+)e(\d+)u(\d+)")
_UK5_MSR_FULL = re.compile(r"^m[0-9]+s[0-9]+r[0-9]+$")
_UK5_MSR_SUFFIX_FULL = re.compile(r"^m[0-9]+s[0-9]+r[0-9]+_[a-zA-Z_]*$")
_UK5_MSR = re.compile(r"^m(\d+)s(\d+)r(\d+)")
_UK5_MCR_FULL = re.compile(r"^m[0-9]+c[0-9]+r[0-9]+$")
_UK5_MCR = re.compile(r"^m(\d+)c(\d+)r(\d+)")
_UK5_MC_FULL = re.compile(r"^m[0-9]+c[0-9]+$")
_UK5_MC = re.compile(r"^m(\d+)c(\d+)")


def str2unitkey5(names) -> np.ndarray:
    """Port of libutil/str2unitkey5.m: parse 'm123s13r1e3u2'-style names
    into [mid, sid, rid, tid, uid] (always a [n, 5] array, matching MATLAB's
    `if ischar(s), s = {s}; end` -- single strings still come back 2D).
    """
    single = isinstance(names, str)
    name_list = [names] if single else list(names)
    out = np.full((len(name_list), 5), -1.0)

    for i, unitkey in enumerate(name_list):
        tmp = None
        if "FP" in unitkey:
            m = _UK5_FP.match(unitkey)
            if m:
                tmp = [int(g) for g in m.groups()]
        elif "TT" in unitkey:
            m = _UK5_TT.match(unitkey)
            if m:
                tmp = [int(g) for g in m.groups()]
        elif "_N" in unitkey:
            m = _UK5_N.match(unitkey)
            if m:
                tmp = [int(g) for g in m.groups()] + [1]
        else:
            if _UK5_MSRSEU_FULL.match(unitkey):
                tmp = [int(g) for g in _UK5_MSRSEU.match(unitkey).groups()]
            elif _UK5_MSR_FULL.match(unitkey) or _UK5_MSR_SUFFIX_FULL.match(unitkey):
                tmp = [int(g) for g in _UK5_MSR.match(unitkey).groups()]
            elif _UK5_MCR_FULL.match(unitkey):
                tmp = [int(g) for g in _UK5_MCR.match(unitkey).groups()]
            elif _UK5_MC_FULL.match(unitkey):
                tmp = [int(g) for g in _UK5_MC.match(unitkey).groups()] + [-1]

        if tmp is None:
            warnings.warn(f"Failed to interpret unitkey {unitkey}")
            tmp = [np.nan] * 5
        elif len(tmp) == 3:
            tmp = tmp + [-1, -1]
        elif len(tmp) == 4:
            # MATLAB: `if unitkey(end) == 'u'` else leaves tmp(5) undefined
            # (a latent bug -- errors in real MATLAB). Intended behavior:
            # only the trailing-'u' case is meaningful; anything else here
            # is a failed parse.
            if unitkey[-1] == "u":
                tmp = tmp + [np.nan]
            else:
                warnings.warn(f"Failed to interpret unitkey {unitkey}")
                tmp = [-1] * 5
        elif len(tmp) != 5:
            warnings.warn(f"Failed to interpret unitkey {unitkey}")
            tmp = [-1] * 5

        out[i, :] = tmp

    return out


# --- sort_psth_structs.m ------------------------------------------------


def sort_psth_structs(psths: dict, name_format: str = "unitkey5"):
    """Port of libtimeseries/sort_psth_structs.m.

    Returns (sorted_names, sorted_psths) -- the 2-output-argument form,
    which is what homogenize_psths.m/get_mpsths_events.m actually use.
    """
    names = list(psths.keys())
    if name_format == "unitkey5":
        keys = str2unitkey5(names)
    elif name_format == "no_sort":
        keys = np.arange(1, len(names) + 1, dtype=float).reshape(-1, 1)
    else:
        raise ValueError(f"Unknown name format: {name_format}")

    # sortrows: lexicographic by columns left-to-right, NaN sorts last.
    keys_sortable = np.where(np.isnan(keys), np.inf, keys)
    order = np.lexsort([keys_sortable[:, c] for c in range(keys_sortable.shape[1] - 1, -1, -1)])

    sorted_names = [names[i] for i in order]
    sorted_psths = [psths[n] for n in sorted_names]
    return sorted_names, sorted_psths


# --- adjust_psth_range.m -------------------------------------------------


def adjust_psth_range(x, psth: Psth, adjust_anyway: bool = False):
    """Port of libtimeseries/adjust_psth_range.m -- trims `psth` to the
    given x range if `psth.x` is a superset (matches MATLAB's `ismember`
    trim). `adjust_anyway=True` needs modify_psth.m, not ported -- see
    CLAUDE.md.
    """
    x_ms = np.round(np.asarray(x, dtype=float) * 1000)
    xl = (x_ms.min(), x_ms.max())
    psth_x_ms = np.round(psth.x * 1000)
    psth_xl = (psth_x_ms.min(), psth_x_ms.max())

    if x_ms.size == psth_x_ms.size and np.array_equal(x_ms, psth_x_ms):
        return psth, True

    if xl[0] >= psth_xl[0] and xl[1] <= psth_xl[1]:
        keep = np.isin(psth_x_ms, x_ms)
        n_time_orig = psth_x_ms.size
        new_psth = dataclasses.replace(psth)
        for f in dataclasses.fields(Psth):
            val = getattr(new_psth, f.name)
            if isinstance(val, np.ndarray) and val.ndim >= 1 and val.shape[-1] == n_time_orig:
                setattr(new_psth, f.name, val[..., keep])
        if x_ms.size == new_psth.x.size and np.array_equal(x_ms, np.round(new_psth.x * 1000)):
            return new_psth, True

    if not adjust_anyway:
        return psth, False

    raise NotImplementedError(
        "adjust_psth_range: adjust_anyway=True needs modify_psth.m, not ported (not exercised by the demo)"
    )


# --- homogenize_psths.m --------------------------------------------------


def homogenize_psths(
    cpsth: dict,
    *,
    x=None,
    n_grp: int | None = None,
    adjust_x_anyway: bool = False,
    check_ginfo: bool = True,
    psth_sort_format: str = "unitkey5",
    valid_x_crit: float = 0.5,
):
    """Port of libtimeseries/homogenize_psths.m (minus the `use_subgrp_psths`
    branch, which needs nullify_psth.m -- not ported, not exercised by the
    demo). The `ginfo` consistency check is done by grouping on
    `(n_grp, unq_grp_label tuple)` and picking the most common combination
    (Python-native `collections.Counter`), rather than replicating MATLAB's
    specific ASCII-sum hash-encoding scheme -- same behavior, different
    mechanism (see CLAUDE.md).

    Returns (psths, x, n_grp, flist, b_valid) -- psths is a dict of just
    the homogenized/valid psths (matches MATLAB's `repack=1` default).
    """
    flist, psth_list = sort_psth_structs(cpsth, psth_sort_format)
    n_psth = len(psth_list)

    if n_psth == 0:
        return {}, np.array([]), 0, flist, np.zeros(0, dtype=bool)

    if check_ginfo and not any(p is not None and p.ginfo is not None for p in psth_list):
        print("all ginfo is not valid. turn off check_ginfo")
        check_ginfo = False

    auto_x = x is None
    if x is not None and np.size(x) == 2:
        rb = next(p.resample_bin for p in psth_list if p is not None)
        step = rb / 1000.0
        x = np.arange(x[0], x[1] + step * 0.5, step)
    if x is None:
        first = next((p for p in psth_list if p is not None), None)
        if first is None:
            return {}, np.array([]), 0, flist, np.zeros(n_psth, dtype=bool)
        x = first.x.copy()

    n_grps = np.full(n_psth, np.nan)
    group_keys = [None] * n_psth
    for i, p in enumerate(psth_list):
        if p is None:
            warnings.warn(f"homogenize_psths(): psth {flist[i]} is empty.")
            continue
        n_grps[i] = p.mean.shape[0]

        if auto_x:
            thresh = p.gnumel[:, None] * valid_x_crit
            valid_rsp = p.numel > thresh
            b_valid_x = np.any(valid_rsp, axis=0)
            x = np.intersect1d(x, p.x[b_valid_x])

        label_tuple = None
        if isinstance(p.ginfo, dict) and "unq_grp_label" in p.ginfo:
            label_tuple = tuple(str(s) for s in np.atleast_1d(p.ginfo["unq_grp_label"]))
        group_keys[i] = (int(n_grps[i]), label_tuple if check_ginfo else None)

    # pick the most common (n_grp, label) combination -- ties break toward
    # whichever Counter.most_common encounters first (deterministic, but
    # not guaranteed to match MATLAB's mode() tie-break exactly).
    if n_grp is None:
        counts = Counter(k for k in group_keys if k is not None)
        if not counts:
            return {}, x, 0, flist, np.zeros(n_psth, dtype=bool)
        chosen_key = counts.most_common(1)[0][0]
        n_grp = chosen_key[0]
        if n_grp > 1:
            print(f"Use number of groups = {n_grp} for PSTHs")
    else:
        counts = Counter(k for k in group_keys if k is not None and k[0] == n_grp)
        chosen_key = counts.most_common(1)[0][0] if counts else (n_grp, None)
        if n_grp > 1:
            print(f"Use number of groups = {n_grp} for PSTHs")

    b_valid = np.zeros(n_psth, dtype=bool)
    adjusted = list(psth_list)
    for i, p in enumerate(psth_list):
        if p is None or p.x is None or p.x.size == 0:
            n_grps[i] = 0
            continue
        new_p, b_match = adjust_psth_range(x, p, adjust_x_anyway)
        adjusted[i] = new_p
        if group_keys[i] == chosen_key and b_match:
            b_valid[i] = True
        else:
            print(f"grp hash does not match. exclude {flist[i]}")

    if not np.any(b_valid):
        return {}, x, n_grp, flist, b_valid

    n_excluded = n_psth - int(np.sum(b_valid))
    if n_excluded:
        print(f"homogenize_psths: excluded {n_excluded} psths")
    else:
        print(f"homogenize_psths: no excluded paths (n={int(np.sum(b_valid))})")

    psths = {flist[i]: adjusted[i] for i in range(n_psth) if b_valid[i]}
    return psths, x, n_grp, flist, b_valid


# --- get_mpsths_events.m --------------------------------------------------


def get_mpsths_events(cpsth: dict, *, event_header=None, b_valid_psths=None, event_std_crit: float = 0.1):
    """Port of libtimeseries/get_mpsths_events.m: median event timing (s)
    across many psths, keyed by event name, indexed by *local* group
    position (matches Psth.event's convention). Simplified: assumes event
    columns agree across psths sharing the same event dict keys, rather
    than replicating MATLAB's column-intersection-and-warn logic for
    mismatched columns (not exercised by the demo -- all psths in a given
    population dataset come from the same experiment/event set in
    practice).
    """
    names, psth_list = sort_psth_structs(cpsth)
    n_psth = len(psth_list)
    if b_valid_psths is None:
        b_valid_psths = np.ones(n_psth, dtype=bool)

    per_event: dict[str, list[np.ndarray]] = {}
    for i, p in enumerate(psth_list):
        if not b_valid_psths[i] or p is None or p.event is None:
            continue
        for name, vals in p.event.items():
            per_event.setdefault(name, []).append(np.asarray(vals, dtype=float))

    if not per_event:
        return None

    max_len = max(len(v) for arrs in per_event.values() for v in arrs)
    combined = {}
    misaligned = []
    header_set = None if event_header is None else (set(event_header) if not isinstance(event_header, str) else {event_header})
    for name, arrs in per_event.items():
        stacked = np.full((len(arrs), max_len), np.nan)
        for r, a in enumerate(arrs):
            stacked[r, : len(a)] = a
        with np.errstate(invalid="ignore"):
            med = np.nanmedian(stacked, axis=0)
            std = np.nanstd(stacked, axis=0)
        combined[name] = med
        if header_set and name in header_set and np.any(std > event_std_crit):
            misaligned.append(name)

    if misaligned:
        warnings.warn(
            f"event {' '.join(misaligned)} is not well aligned across sessions (std > {event_std_crit}s)"
        )

    return combined


# --- set_mpsth_titles.m --------------------------------------------------


def set_mpsth_titles(flist):
    """Port of libtimeseries/set_mpsth_titles.m: strip a common 'm<id>'
    prefix from titles when every name shares the same mouse id."""
    mids = []
    for name in flist:
        m = re.match(r"m(\d+)", name)
        mids.append(int(m.group(1)) if m else None)

    if all(m is not None for m in mids) and len(set(mids)) == 1:
        return [re.sub(r"m[0-9]*", "", name) for name in flist]
    return list(flist)


# --- plot_continuous_array.m ----------------------------------------------


def plot_continuous_array(x, array_resp, grp_idx, skip_nan: bool = False, ax=None):
    """Port of libtimeseries/plot_continuous_array.m: MATLAB's own comment
    says "I switched to image_continuous_array, but just leave it for
    compatibility" -- reuses image_continuous_array's core (no clim
    adjustment, matching the simpler original) plus mark_group_on_plot's
    square markers instead of image_continuous_array's split-line style.
    """
    ginfo = grp2coloridx(grp_idx)
    ax, _im = image_continuous_array(
        x, array_resp, grp_idx, ax=ax, cmap=ginfo.cmap, adjust_clim=0, skip_nan=skip_nan
    )
    mark_group_on_plot(ax, grp_idx, ginfo.cmap, ginfo.n_color)
    return ax


# --- plot_mpsths.m --------------------------------------------------------


def _brighter3(cmap):
    """Port of the `brighter(brighter(brighter(x)))` call plot_mpsths.m
    uses for individual-psth line color -- lighten toward white."""
    cmap = np.asarray(cmap, dtype=float)
    out = cmap.copy()
    for _ in range(3):
        out = out + (1.0 - out) * 0.5
    return out


def plot_mpsths(
    cpsth: dict,
    *,
    ax=None,
    individual_psths: bool = False,
    event_header=None,
    plot_type: str = "line",
    base_lim=None,
    errbar_type: str = "patch",
    show_legend: bool = True,
    homogenize: bool = True,
    x=None,
    n_grp: int | None = None,
    valid_x_crit: float = 0.5,
    subsample_x: int = 1,
    grp_lim: int = 10,
):
    """Port of libtimeseries/plot_mpsths.m. Statistical testing
    (test_diff/test_timediff/btw_grp_test='paired'/x_base, which MATLAB's
    version passes to compute_avggrp) is dropped -- this port's
    compute_avggrp never implements it, consistent with the existing
    scope decision (see CLAUDE.md); the mean/SEM this function displays
    doesn't depend on it.
    """
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots()

    if not cpsth:
        return None, {}

    n_tot_psths = len(cpsth)

    if homogenize:
        psths, x, n_grp, _flist, _b_valid = homogenize_psths(
            cpsth, x=x, n_grp=n_grp, check_ginfo=True, valid_x_crit=valid_x_crit
        )
    else:
        psths = cpsth
        first = next(iter(psths.values()))
        n_grp = first.mean.shape[0]
        x = first.x

    n_homogenized = len(psths)
    if n_homogenized == 0:
        ax.set_title(f"n=0/nHo=0/nTot={n_tot_psths} (nG={n_grp})")
        return None, psths

    names, psth_list = sort_psth_structs(psths)
    n_psth = len(names)
    ax.set_title(f"n={n_psth}/nHo={n_homogenized}/nTot={n_tot_psths} (nG={n_grp})")

    line_color = get_cmap(n_grp)

    if plot_type == "line" and individual_psths:
        tmp_header = event_header if event_header else None
        for p in psth_list:
            plot_psma(
                p,
                eb_type="none",
                cmap=_brighter3(line_color),
                ax=ax,
                event_header=tmp_header,
                subsample_x=subsample_x,
                show_legend=False,
            )

    comb_means = np.full((n_psth * n_grp, x.size), np.nan)
    comb_grp = np.full(n_psth * n_grp, np.nan)
    for i, p in enumerate(psth_list):
        row = slice(i * n_grp, (i + 1) * n_grp)
        comb_means[row, :] = p.mean
        comb_grp[row] = p.gname

    if base_lim is not None and not any(np.isnan(base_lim)):
        lo, hi = base_lim
        b_win = (x >= lo) & (x < hi)
        with np.errstate(invalid="ignore"):
            base_rate = np.nanmean(comb_means[:, b_win], axis=1)
        comb_means = comb_means - base_rate[:, None]

    avg_psth = compute_avggrp(x, comb_means, comb_grp, grp_lim=grp_lim)

    for p in psth_list:
        if p.ginfo is not None:
            avg_psth.ginfo = p.ginfo
            break

    avg_psth.event = get_mpsths_events(psths, event_header=event_header)

    if plot_type == "line":
        plot_psma(
            avg_psth,
            eb_type=errbar_type,
            cmap=line_color,
            ax=ax,
            show_legend=show_legend,
            event_header=event_header,
            subsample_x=subsample_x,
        )
        ax.axvline(0, color="k", linestyle=":", linewidth=0.5)
        ax.axhline(0, color="k", linestyle=":", linewidth=0.5)
        with np.errstate(invalid="ignore"):
            pct_bnd = np.nanpercentile(comb_means, [1, 99])
        rng = pct_bnd[1] - pct_bnd[0]
        yl = (pct_bnd[0] - rng * 0.1, pct_bnd[1] + rng * 0.1)
        if yl[0] != yl[1] and not any(np.isnan(yl)):
            ax.set_ylim(yl)

    elif plot_type == "image":
        ginfo = grp2coloridx(avg_psth.grp)
        grp_idx = ginfo.grp_idx
        n_row = grp_idx.size
        order = np.lexsort((np.arange(n_row), np.where(np.isnan(grp_idx), np.inf, grp_idx)))
        plot_continuous_array(avg_psth.x, avg_psth.rate_rsp[order, :], grp_idx[order], skip_nan=True, ax=ax)

        if event_header and avg_psth.event:
            cols = [event_header] if isinstance(event_header, str) else list(event_header)
            cols = [c for c in cols if c in avg_psth.event]
            if cols:
                events_ms = np.column_stack([avg_psth.event[c] * 1000.0 for c in cols])
                n_g = events_ms.shape[0]
                plot_events_on_psth(ax, events_ms, np.zeros(n_g), np.arange(1, n_g + 1), cols)

        ax.set_ylabel("Neuron #")
        ax.set_xlabel("Time (s)")

    return avg_psth, psths


# --- plot_mpsth_xneuron.m -------------------------------------------------


def plot_mpsth_xneuron(
    cpsth: dict,
    *,
    event_header=None,
    errbar_type: str = "none",
    n_col: int | None = None,
    n_row: int | None = None,
    xl=None,
):
    """Port of libtimeseries/plot_mpsth_xneuron.m -- `plot_type='psth'`
    only (the default, and what the demo uses). `plot_type='both'` needs
    plot_timecourse's `use_this_psth` reuse path, out of scope (see
    plot_timecourse.py's own scope notes).
    """
    import matplotlib.pyplot as plt

    names, psth_list = sort_psth_structs(cpsth)
    n_f = len(names)
    if n_row is None and n_col is None:
        n_row = n_f
        n_col = 1
    elif n_row is None:
        n_row = int(np.ceil(n_f / n_col))
    elif n_col is None:
        n_col = int(np.ceil(n_f / n_row))

    fig, axes = plt.subplots(n_row, n_col, figsize=(4 * n_col, 2.2 * n_row), squeeze=False, sharex=True)
    axes_flat = axes.ravel()

    data_titles = set_mpsth_titles(names)

    for i, (name, p) in enumerate(zip(names, psth_list)):
        ax = axes_flat[i]
        plot_psma(p, eb_type=errbar_type, ax=ax, event_header=event_header, show_legend=(i == 0))
        ax.axvline(0, color="k", linestyle=":", linewidth=0.5)
        if xl is not None:
            ax.set_xlim(xl)
        ax.set_title(data_titles[i], fontsize=8)

    for ax in axes_flat[n_f:]:
        ax.axis("off")

    fig.tight_layout()
    return fig, axes_flat[:n_f], names, psth_list
