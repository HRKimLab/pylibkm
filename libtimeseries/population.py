# Multi-session/population plotting -- port of plot_mpsths.m and
# plot_mpsth_xneuron.m, plus their hard dependencies (homogenize_psths.m,
# sort_psth_structs.m/str2unitkey5.m, adjust_psth_range.m,
# get_mpsths_events.m, plot_continuous_array.m, set_mpsth_titles.m). See
# CLAUDE.md for what's intentionally not ported from this category.
import contextlib
import dataclasses
import io
import re
import warnings

import numpy as np

from .avggrp import Psth, compute_avggrp
from .colors import get_cmap, get_parula_cmap, resolve_cmap
from .grouping import grp2coloridx
from .plot_timecourse import get_plot_range, image_continuous_array, mark_group_on_plot, plot_events_on_psth, plot_psma, plot_timecourse

# is_sk_member/is_uk_member are real libpopulation files (filter_psth.m's
# own MATLAB dependencies), imported here the same "backwards-looking"
# direction real MATLAB itself has -- libpopulation/grouping.py has no
# import of anything in libtimeseries, so this isn't circular, just an
# unusual layering that faithfully matches the source.
from libpopulation.grouping import is_sk_member, is_uk_member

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
    trim), or (if `adjust_anyway`) reindexes `psth` onto the given x grid
    even where it isn't a superset, NaN-padding positions the original
    `psth.x` doesn't have (port of modify_psth.m's 'adjust_x' op -- the
    only one of its 11 ops this path needs, so no separate modify_psth
    module; Psth's fields are static dataclass fields, not a dynamic
    MATLAB struct, so modify_psth.m's struct/cell/double dispatch doesn't
    apply here).

    Known deviation: real MATLAB's adjust_x_anyway=true path returns
    psth.x in MILLISECONDS, not seconds -- adjust_psth_range.m's local
    `x` variable is overwritten to ms on line 9 (`x = round(1000*x)`,
    for floating-point-safe comparison) and that same ms-scaled variable
    is passed straight through to modify_psth's 'adjust_x' op, which
    assigns it directly to ret_psth.x. This is inconsistent with every
    other Psth in the pipeline and this project's "everything downstream
    of compute_rate_md/compute_avggrp is in seconds" convention -- almost
    certainly unintentional (the ms conversion further up is clearly only
    meant for internal comparison, not to leak into the output). This
    implements the evidently intended behavior instead: psth.x stays in
    seconds (the original `x` argument).
    """
    x = np.asarray(x, dtype=float)
    x_ms = np.round(x * 1000)
    xl = (x_ms.min(), x_ms.max())
    psth_x_ms = np.round(psth.x * 1000)
    psth_xl = (psth_x_ms.min(), psth_x_ms.max())

    if x_ms.size == psth_x_ms.size and np.array_equal(x_ms, psth_x_ms):
        return psth, True

    n_time_orig = psth_x_ms.size

    if xl[0] >= psth_xl[0] and xl[1] <= psth_xl[1]:
        keep = np.isin(psth_x_ms, x_ms)
        new_psth = dataclasses.replace(psth)
        for f in dataclasses.fields(Psth):
            val = getattr(new_psth, f.name)
            if isinstance(val, np.ndarray) and val.ndim >= 1 and val.shape[-1] == n_time_orig:
                setattr(new_psth, f.name, val[..., keep])
        if x_ms.size == new_psth.x.size and np.array_equal(x_ms, np.round(new_psth.x * 1000)):
            return new_psth, True

    if not adjust_anyway:
        return psth, False

    # modify_psth.m's 'adjust_x' op: reindex every time-series field onto
    # the target x grid, NaN-padding positions psth.x doesn't have.
    psth_x_list = psth_x_ms.tolist()
    idx_in_psth = {v: i for i, v in enumerate(psth_x_list)}
    i_psth = np.array([idx_in_psth.get(v, -1) for v in x_ms.tolist()])
    found = i_psth >= 0

    new_psth = dataclasses.replace(psth)
    for f in dataclasses.fields(Psth):
        val = getattr(new_psth, f.name)
        if not (isinstance(val, np.ndarray) and val.ndim >= 1 and val.shape[-1] == n_time_orig):
            continue
        if f.name == "x":
            setattr(new_psth, f.name, x)
            continue
        new_val = np.full(val.shape[:-1] + (x_ms.size,), np.nan)
        new_val[..., found] = val[..., i_psth[found]]
        setattr(new_psth, f.name, new_val)

    return new_psth, True


# --- homogenize_psths.m --------------------------------------------------


def _mode_smallest_tie(vals: np.ndarray) -> float:
    """MATLAB mode()-compatible reduction: the most-frequent value, ties
    broken toward the smallest candidate (MATLAB's own documented mode()
    tie-break rule). NaN-safe (NaNs excluded before counting)."""
    vals = vals[~np.isnan(vals)]
    if vals.size == 0:
        return np.nan
    uniq, counts = np.unique(vals, return_counts=True)  # np.unique sorts ascending
    return float(uniq[counts == counts.max()][0])


def homogenize_psths(
    cpsth: dict,
    *,
    x=None,
    n_grp: int | None = None,
    adjust_x_anyway: bool = False,
    check_ginfo: bool = True,
    psth_sort_format: str = "unitkey5",
    valid_x_crit: float = 0.5,
    repack: bool = True,
    use_subgrp_psths: bool = False,
):
    """Port of libtimeseries/homogenize_psths.m.

    `use_subgrp_psths` (homogenize_psths.m:153-204): the first valid psth's
    `gname` is the group superset; a psth whose groups are a strict subset
    of it is expanded to the full set -- its per-group time courses (mean,
    sem, std, pBaseDiff, ...) get NaN rows for the missing groups, `gnumel`
    gets zeros, `gname`/`n_grp` become the superset -- and is kept.
    Like MATLAB, `grp`, `pDiff`, `roc`, `rate_rsp`, `array_rsp` and `event`
    are left as they were. Deviation: MATLAB also leaves `numel` and
    `idx_sorted_by_num` in subset form and sets `n_grp` to a scalar, so its
    plot_psma then reads the wrong rows (or errors) for the expanded psth;
    here `numel`/`n_grp` are expanded like `gnumel` (zeros for the missing
    groups) and `idx_sorted_by_num` is mapped to superset positions.

    The `ginfo` consistency check replicates real MATLAB's exact
    ASCII-sum hash-encoding scheme: `grp_hash = sum(ord(c) for c in
    ''.join(unq_grp_label)) * 10000 + n_grp` per psth, then the *modal*
    `grp_hash` across all psths (MATLAB's `mode()`, ties broken toward
    the smallest hash value) becomes the accepted pattern -- a psth is
    kept only on an *exact* hash match, not just a matching `n_grp`.
    An earlier version of this port instead grouped by `(n_grp,
    unq_grp_label tuple)` via Python's `collections.Counter`, on the
    (wrong) assumption that "same behavior, different mechanism" would
    always agree with MATLAB's own tie-break -- a real, visible bug: for
    `pop_DASensor_ramping.py`'s `VR_REW_SIZE2` tag, 9 sessions split into
    a genuine 4-vs-4 tie between two label patterns
    (`Rew=8/46` vs `Rew=25/150`), and `Counter.most_common()`'s
    insertion-order tie-break picked the *other* 4-session group than
    MATLAB's `mode()` did -- averaging over a materially different
    subject set, not just a cosmetic difference (confirmed via the
    MATLAB MCP tool: real MATLAB's own `homogenize_psths.m` source
    literally computes `grplabel_hashs(iR) = sum(double(cat(2,
    ginfo.unq_grp_label{:})))`, matching what's implemented here).

    `cpsth` may be a `dict[str, Psth]` (sorted by `psth_sort_format`) or a
    list (MATLAB cell array: kept in order, names `r1..rN`, None = empty).

    Returns (psths, x, n_grp, flist, b_valid). With `repack=True` (MATLAB's
    default) `psths` holds only the valid psths and `flist`/`b_valid` are
    filtered to match (all True). With `repack=False` every slot is kept in
    its original position and invalid ones become None (MATLAB `[]`); this is
    what `cat_tpsths` uses. Same container type as the input.
    """
    is_list = isinstance(cpsth, (list, tuple))
    if is_list:
        # MATLAB's cell-array input: names are r1..rN, order kept (no sort)
        psth_list = list(cpsth)
        flist = [f"r{i + 1}" for i in range(len(psth_list))]
    else:
        flist, psth_list = sort_psth_structs(cpsth, psth_sort_format)
    n_psth = len(psth_list)

    def _pack(psths_dict, b_valid):
        if repack:
            return list(psths_dict.values()) if is_list else psths_dict
        # repack=0: keep every slot in order, invalid ones emptied (MATLAB `[]`)
        kept = [adjusted_or(i) if b_valid[i] else None for i in range(n_psth)]
        return kept if is_list else dict(zip(flist, kept))

    adjusted_cache: dict[int, object] = {}

    def adjusted_or(i):
        return adjusted_cache.get(i, psth_list[i])

    if n_psth == 0:
        return ([] if is_list else {}), np.array([]), 0, flist, np.zeros(0, dtype=bool)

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
    grp_hash_vals = np.full(n_psth, np.nan)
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

        if check_ginfo:
            if label_tuple is not None:
                ascii_hash = sum(ord(c) for c in "".join(label_tuple))
                grp_hash_vals[i] = ascii_hash * 10000 + n_grps[i]
            # else stays NaN -- matches real MATLAB's "exclude ... ginfo is
            # empty (cannot check ginfo homogeneity)" branch (n_hashs stays
            # NaN there too, so this psth can never match the chosen hash).
        else:
            grp_hash_vals[i] = n_grps[i]  # hash contribution is 0 when check_ginfo is off

    # pick the modal grp_hash (real MATLAB's mode(), ties broken toward the
    # smallest hash value -- see _mode_smallest_tie and this function's
    # docstring for why this must match MATLAB's exact tie-break, not just
    # "some" most-common selection).
    if n_grp is None:
        grp_hash = _mode_smallest_tie(grp_hash_vals)
        if np.isnan(grp_hash):
            return {}, x, 0, flist, np.zeros(n_psth, dtype=bool)
        n_grp = int(grp_hash % 10000)
        if n_grp > 1:
            print(f"Use number of groups = {n_grp} for PSTHs")
    else:
        mask = ~np.isnan(grp_hash_vals) & (n_grps == n_grp)
        grp_hash = _mode_smallest_tie(grp_hash_vals[mask]) if np.any(mask) else np.nan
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
        adjusted_cache[i] = new_p
        if not np.isnan(grp_hash) and grp_hash_vals[i] == grp_hash and b_match:
            b_valid[i] = True
        else:
            print(f"grp hash does not match. exclude {flist[i]}")

    if use_subgrp_psths and np.any(b_valid):
        i_ref = int(np.flatnonzero(b_valid)[0])
        ref_grp = np.asarray(adjusted[i_ref].gname, dtype=float).ravel()
        print(f"use group superset of: {ref_grp}")
        for i, p in enumerate(adjusted):
            if p is None or p.gname is None:
                continue
            g = np.asarray(p.gname, dtype=float).ravel()
            b_member = np.isin(g, ref_grp)
            if np.all(b_member) and b_member.sum() == n_grp:
                if not b_valid[i]:
                    raise AssertionError("group matches exactly but psths is not valid. why?")
                continue
            if np.all(b_member) and b_member.sum() < n_grp:
                adjusted[i] = _expand_to_grp_superset(p, ref_grp, n_grp)
                adjusted_cache[i] = adjusted[i]
                b_valid[i] = True
                print(f"{i + 1}th psth: expanded # of groups ({int(b_member.sum())} => {n_grp})")

    n_excluded = n_psth - int(np.sum(b_valid))
    if n_excluded:
        print(f"homogenize_psths: excluded {n_excluded} psths")
    else:
        print(f"homogenize_psths: no excluded paths (n={int(np.sum(b_valid))})")

    if not np.any(b_valid):
        # MATLAB returns before repacking; its `psths` output is then unset.
        return ([] if is_list else {}), x, n_grp, flist, b_valid

    psths = {flist[i]: adjusted[i] for i in range(n_psth) if b_valid[i]}
    if repack:
        b_valid = np.ones(int(b_valid.sum()), dtype=bool)
        flist = [f for f in psths]
    return _pack(psths, b_valid), x, n_grp, flist, b_valid


def _expand_to_grp_superset(p: Psth, ref_grp, n_grp: int) -> Psth:
    """homogenize_psths.m:168-196: nullify_psth, then refill a subset psth's
    groups into the superset `ref_grp`'s rows."""
    from .psth_ops import nullify_psth

    i_member = np.searchsorted(ref_grp, np.asarray(p.gname, dtype=float).ravel()) \
        if np.all(np.diff(ref_grp) > 0) else \
        np.array([int(np.flatnonzero(ref_grp == v)[0]) for v in np.asarray(p.gname, dtype=float).ravel()])
    n_time = np.asarray(p.x).size
    tmp = nullify_psth(p, None, n_grp)
    keep = {"x", "grp", "pDiff", "roc", "array_rsp", "rate_rsp", "event"}
    for f in dataclasses.fields(Psth):
        name = f.name
        if name in keep or name in ("cmap", "n_color", "ginfo", "grpid", "resample_bin", "win_len", "p2"):
            continue
        if name in ("gnumel", "n_grp"):
            # MATLAB: gnumel expanded with zeros; n_grp set to the scalar n_grp
            # (see the docstring for why n_grp is expanded like gnumel here)
            gn = np.zeros(n_grp)
            gn[i_member] = np.asarray(getattr(p, name), dtype=float).ravel()
            setattr(tmp, name, gn)
        elif name == "gname":
            tmp.gname = np.asarray(ref_grp).copy()
        elif name == "idx_sorted_by_num":
            tmp.idx_sorted_by_num = i_member[np.asarray(p.idx_sorted_by_num, dtype=int).ravel() - 1] + 1
        elif name == "numel":
            a = np.zeros((n_grp, n_time))
            a[i_member, :] = p.numel
            tmp.numel = a
        else:
            orig = getattr(p, name)
            if isinstance(orig, np.ndarray) and orig.ndim == 2 and orig.shape[1] == n_time:
                a = np.full((n_grp, n_time), np.nan)
                a[i_member, :] = orig
                setattr(tmp, name, a)
    for name in ("pDiff", "roc", "array_rsp", "rate_rsp", "event"):
        setattr(tmp, name, copy_value(getattr(p, name)))
    tmp.cmap = get_cmap(n_grp)
    tmp.n_color = n_grp
    return tmp


def copy_value(v):
    import copy

    return copy.deepcopy(v)


# --- get_mpsths_events.m --------------------------------------------------


def get_mpsths_events(cpsth: dict, *, event_header=None, b_valid_psths=None, event_std_crit: float = 0.1,
                      check_event_timing: int = 2):
    """Port of libtimeseries/get_mpsths_events.m: median event timing (s)
    across many psths, keyed by event name, indexed by *local* group
    position (matches Psth.event's convention). Simplified: assumes event
    columns agree across psths sharing the same event dict keys, rather
    than replicating MATLAB's column-intersection-and-warn logic for
    mismatched columns (not exercised by the demo -- all psths in a given
    population dataset come from the same experiment/event set in
    practice).

    `check_event_timing` says what happens when a shown event (in
    `event_header`) varies across psths by more than `event_std_crit` s:
    0 prints, 1 warns, 2 (default) warns too -- MATLAB opens a msgbox
    dialog there, which has no non-GUI equivalent -- and 3 raises.
    """
    if check_event_timing not in (0, 1, 2, 3):
        raise ValueError(f"check_event_timing must be 0-3, got {check_event_timing!r}")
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
        with np.errstate(invalid="ignore"), warnings.catch_warnings():
            warnings.simplefilter("ignore", RuntimeWarning)
            med = np.nanmedian(stacked, axis=0)
            # grpstats(..., @std): sample std (N-1) per group across psths
            std = np.nanstd(stacked, axis=0, ddof=1)
        combined[name] = med
        if header_set and name in header_set and np.any(std > event_std_crit):
            misaligned.append((name, np.nanmax(std)))

    if misaligned:
        msg = (f"event {' '.join(n for n, _ in misaligned)} is not well aligned across sessions "
               f"(max std = {' '.join(f'{v:.2f}' for _, v in misaligned)} > {event_std_crit:.1f} s)")
        if check_event_timing == 0:
            print(msg)
        elif check_event_timing in (1, 2):
            warnings.warn(msg)
        else:
            raise ValueError(msg)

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


# --- filter_psth.m ---------------------------------------------------------


def filter_psth(cpsth: dict, *filters, verbose: bool = True) -> tuple[dict, dict]:
    """Port of filter_psth.m: AND-combines any number of filters against a
    `dict[str, Psth]` "cPSTH", returning (psth_in, psth_out).

    Each filter may be:
    - a list of dataname/regex strings (or a bare string): matched via
      is_sk_member.
    - a numeric unitkey5 array ([n_filter, 5] or [n_filter, 3], NaN =
      wildcard): matched via is_uk_member.
    - a bool array the same length as the psth dict: used directly.
    None/empty filters are skipped (matches MATLAB's `isempty` skip) --
    lets callers pass an optional filter that's sometimes not set without
    special-casing it. `verbose` replaces MATLAB's positional
    `'verbose', 0/1` pair (unnecessary in Python's keyword-arg model).
    """
    flist, cpsth_list = sort_psth_structs(cpsth, "no_sort")
    b = np.ones(len(flist), dtype=bool)

    for psth_filter in filters:
        if psth_filter is None:
            continue
        if isinstance(psth_filter, np.ndarray) and psth_filter.dtype == bool:
            if psth_filter.size == 0:
                continue
            b1 = psth_filter.ravel()
        elif isinstance(psth_filter, str) or isinstance(psth_filter, (list, tuple)):
            if len(psth_filter) == 0:
                continue
            b1 = is_sk_member(flist, psth_filter)
        else:
            arr = np.atleast_1d(np.asarray(psth_filter, dtype=float))
            if arr.size == 0:
                continue
            if arr.size == 1:
                raise ValueError(f"Unknown filter: {psth_filter!r}")
            b1 = is_uk_member(flist, arr)
        b = b & b1

    psth_in = {flist[i]: cpsth_list[i] for i in range(len(flist)) if b[i]}
    psth_out = {flist[i]: cpsth_list[i] for i in range(len(flist)) if not b[i]}

    if verbose:
        if filters and isinstance(filters[0], (list, tuple)) and len(psth_in) == len(filters[0]):
            print(f"filter_psth: # of filtered psths matches to # of individually requested psths (n={len(psth_in)}): ")
        else:
            print(f"filter_psth: filtered psths (n={len(psth_in)}): {' '.join(psth_in)} ")

    return psth_in, psth_out


# --- plot_mpsths.m --------------------------------------------------------


def _brighter3(cmap):
    """Port of the `brighter(brighter(brighter(x)))` call plot_mpsths.m
    uses for individual-psth line color -- lighten toward white."""
    cmap = np.asarray(cmap, dtype=float)
    out = cmap.copy()
    # brighter.m: v = 0.2 + 0.8*v per step
    for _ in range(3):
        out = 0.2 + out * 0.8
    return out


def select_representative_psths(psths: dict, per_subject: int) -> tuple[dict, int]:
    """Port of select_representative_psths.m: pick the first `per_subject`
    psths (ascending unitkey5 sort order) for each unique subject (mid),
    to avoid pseudo-replication when averaging across sessions from the
    same animal. Returns (psths_out, n_subject)."""
    names = list(psths.keys())
    ukey = str2unitkey5(names)
    order = np.lexsort(tuple(ukey[:, c] for c in range(ukey.shape[1] - 1, -1, -1)))
    names_sorted = [names[i] for i in order]
    mids = ukey[order, 0]

    unq_mids = np.unique(mids)
    out = {}
    for mid in unq_mids:
        idx = np.flatnonzero(mids == mid)
        n_ses = min(idx.size, per_subject)
        if n_ses != per_subject:
            warnings.warn(f"m{int(mid)} has {n_ses} (< {per_subject}) representative psths")
        for i in idx[:n_ses]:
            out[names_sorted[i]] = psths[names_sorted[i]]
    return out, int(unq_mids.size)


def count_mpsths_n(psths: dict) -> dict:
    """Count what a cPSTH dict contains (same as MATLAB's count_mpsths_n.m).

    Returns n_animal (unique 'm<id>'; None if any name has no animal id),
    n_dataset (unique animal+session+run; a name that does not parse counts as
    its own dataset), n_trial and n_psth. n_trial sums each psth's n_grp, so
    trials without a group are not counted. Psths of one dataset (several
    neurons) share the same trials, so a dataset counts once, with its largest
    psth. A psth built from session averages has sessions as its 'trials'.
    """
    names = list(psths)
    ukey = str2unitkey5(names)[:, :3] if names else np.zeros((0, 3))
    trials = {}
    for name, key in zip(names, ukey):
        k = tuple(int(v) for v in key) if np.all(np.isfinite(key)) and key[0] >= 0 and key[1] >= 0 else name
        n = int(np.nansum(np.asarray(psths[name].n_grp, dtype=float)))
        trials[k] = max(trials.get(k, 0), n)
    mids = ukey[:, 0]
    has_mid = len(names) > 0 and np.all(np.isfinite(mids) & (mids >= 0))
    return {"n_animal": int(np.unique(mids).size) if has_mid else None,
            "n_dataset": len(trials), "n_trial": sum(trials.values()), "n_psth": len(names)}


def _counts_title(psths: dict) -> str:
    """'8 mice, 8 datasets, 991 trials' (+ ', N neurons' if datasets have several)."""
    c = count_mpsths_n(psths)

    def fmt(n, one, many):
        return f"{n} {one if n == 1 else many}"

    parts = [] if c["n_animal"] is None else [fmt(c["n_animal"], "mouse", "mice")]
    parts += [fmt(c["n_dataset"], "dataset", "datasets"), fmt(c["n_trial"], "trial", "trials")]
    if c["n_psth"] > c["n_dataset"]:
        parts.append(fmt(c["n_psth"], "neuron", "neurons"))
    return ", ".join(parts)


# plot_mpsths.m options with no Python equivalent (raise if passed).
_UNPORTED_PLOT_MPSTHS_OPTIONS = ()  # every plot_mpsths.m option is ported

# plot_mpsth_xneuron.m options with no Python equivalent (raise if passed).
_UNPORTED_PLOT_MPSTH_XNEURON_OPTIONS = (
    "parent_panel", "parent_ax", "axis_type",
)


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
    adjust_x_anyway: bool = False,
    check_ginfo: bool = True,
    per_subject: int | None = None,
    grp_xlim=None,
    cmap=None,
    test_diff: bool = True,
    test_type: str = "nonpar",
    x_base=-1.0,
    mark_diff: bool = False,
    individual_events: bool | None = None,
    tag_grp: bool = False,
    line_color=None,
    smooth_win: int | None = None,
    norm_method: str = "none",
    psth_sort_format: str | None = None,
    adjust_clim=None,
    y_sigmark=None,
    pct_basediff: bool = False,
    h_psth=None,
    avg_grp=None,
    sort_by_grp: bool = True,
    legend_gnum: bool = False,
    auto_filter_x: bool = True,
    color_event_by_grp: bool = False,
    check_event_timing: int = 2,
    use_subgrp_psths: bool = False,
    grp_order_only: bool = False,
    title_style: str = "detail",
    **unported,
):
    """Port of libtimeseries/plot_mpsths.m.

    `title_style`: 'detail' (default) puts the number of animals, datasets and
    trials in the averaged psths (see count_mpsths_n) above the 'n=/nHo=/nTot='
    line (for plot_type 'image', above the image's own 'N=' line); 'simple'
    shows that line alone.

    Options passed on as in MATLAB: `y_sigmark`, `legend_gnum`,
    `auto_filter_x`, `color_event_by_grp` (plot_psma), `check_event_timing`
    (get_mpsths_events), `use_subgrp_psths` (homogenize_psths).
    `avg_grp` (one value per input psth; needs n_grp == 1 and
    psth_sort_format='no_sort') averages psths by avg_grp instead of by
    their own groups and colours individual lines by it.
    `grp_order_only` pools groups by position (1st, 2nd, ...) instead of by
    gname. `sort_by_grp` (image plot) orders rows by group. `pct_basediff`
    overlays, on a right-hand axis, the fraction of psths x groups whose
    pBaseDiff < 0.05 at each time point (MATLAB's superimpose_axes).
    `h_psth` is accepted and ignored: MATLAB overwrites it before reading it.

    `norm_method` ('none', 'max' (97th percentile), 'zscore',
    'zscore_eachgrp', 'roc' (uses each psth's saved `roc`)) normalizes each
    psth's mean before averaging (plot_mpsths.m:196-211). `smooth_win`
    re-smooths the stacked means with a `smooth_win`-sample boxcar
    (MATLAB conv2 'same'). `line_color` ([n_grp, 3]) overrides the group
    colors; with fewer colors than groups MATLAB warns and uses get_cmap.
    `psth_sort_format` defaults to 'no_sort' for plot_type 'image' and
    'unitkey5' otherwise, like MATLAB. `adjust_clim` is accepted and
    ignored: plot_mpsths.m has no such option and MATLAB's process_varargin
    drops it (callers such as pop_DARampingSU.m pass it anyway).

    `individual_events` (plot_mpsths.m:82-87): draw event markers on each
    individual psth; defaults to `individual_psths`, and True without
    individual_psths raises like MATLAB. `tag_grp`: passed to plot_psma, which
    tags each group's artists 'G<i>' (matplotlib gid).

    `test_diff` (default True, like MATLAB) runs compute_avggrp's tests on
    the per-session group means with btw_grp_test='paired' and test_bin=1
    (plot_mpsths.m:239-240), filling avg_psth.pDiff/pBaseDiff; `mark_diff`
    (default False, like MATLAB) draws them. MATLAB options listed in
    _UNPORTED_PLOT_MPSTHS_OPTIONS raise NotImplementedError.

    `per_subject` (see select_representative_psths) picks the first N
    psths per subject before averaging, to avoid pseudo-replication when
    a subject contributes multiple sessions -- title then reports
    `nS=<n_subject>` alongside n/nHo/nTot/nG, matching real MATLAB.

    `grp_xlim` ([n_grp, 2], NaN-able) is a pure pass-through to plot_psma
    (real MATLAB's plot_mpsths.m does the same -- the actual per-group
    x-window clip lives in plot_psma.m, not here). NaN in a row means
    "show nothing for this group on this axis" (MATLAB's own `x <
    grp_xlim(iG,2)` comparison is false for a NaN bound, same IEEE754
    semantics as NumPy) -- used to split one multi-group psth's groups
    across several separately-drawn axes, not as an "unlimited" sentinel.

    `cmap` is the explicit-parameter equivalent of MATLAB's script-global
    `gP.cmap` override (see `colors.resolve_cmap`) -- pass it when a real
    caller sets `gP.cmap` before calling `plot_mpsths`/`plot_mpsths_table`
    (common across the DARamping script family, e.g. `gP.cmap =
    gP.cs.autumn`), so the rendered group colors match MATLAB's.
    """
    import matplotlib.pyplot as plt

    from ._unported import raise_if_unported

    raise_if_unported("plot_mpsths", unported, _UNPORTED_PLOT_MPSTHS_OPTIONS)
    if plot_type not in ("line", "image"):
        raise ValueError(f"Unknown plot_type: {plot_type}")
    if title_style not in ("simple", "detail"):
        raise ValueError(f"title_style must be 'simple' or 'detail', not {title_style!r}")

    if ax is None:
        _, ax = plt.subplots()

    if not cpsth:
        return None, {}

    n_tot_psths = len(cpsth)

    if psth_sort_format is None:
        psth_sort_format = "no_sort" if plot_type == "image" else "unitkey5"
    if norm_method not in ("none", "max", "zscore_eachgrp", "zscore", "roc"):
        raise ValueError(f"Unknown norm_method: {norm_method}")

    if homogenize:
        psths, x, n_grp, _flist, _b_valid = homogenize_psths(
            cpsth, x=x, n_grp=n_grp, adjust_x_anyway=adjust_x_anyway, check_ginfo=check_ginfo,
            valid_x_crit=valid_x_crit, psth_sort_format=psth_sort_format, use_subgrp_psths=use_subgrp_psths,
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

    n_subject = None
    if per_subject is not None:
        psths, n_subject = select_representative_psths(psths, per_subject)

    names, psth_list = sort_psth_structs(psths, psth_sort_format)
    n_psth = len(names)
    n_txt = f"nG={n_grp}" if n_subject is None else f"nS={n_subject},nG={n_grp}"
    simple_title = f"n={n_psth}/nHo={n_homogenized}/nTot={n_tot_psths} ({n_txt})"

    if line_color is None or np.atleast_2d(line_color).shape[0] < n_grp:
        if line_color is not None:
            warnings.warn(f"# of color ({np.atleast_2d(line_color).shape[0]}) < # of groups ({n_grp}). use get_cmap")
        line_color = resolve_cmap(n_grp, cmap)
    else:
        line_color = np.atleast_2d(np.asarray(line_color, dtype=float))

    if avg_grp is not None:
        # plot_mpsths.m:138-147
        avg_grp = np.asarray(avg_grp, dtype=float)
        if avg_grp.ndim == 1:
            avg_grp = avg_grp[:, None]
        if n_grp != 1:
            raise AssertionError("per-psth group should be 1 when arg_grp is given")
        if n_tot_psths != avg_grp.shape[0]:
            raise AssertionError("# of avg_grp should match # of input psths")
        if n_homogenized != avg_grp.shape[0]:
            raise AssertionError("# of avg_grp should match # of homogenized psths")
        if psth_sort_format != "no_sort":
            raise AssertionError("sort option should be no_sort with avg_grp")
        avg_ginfo = grp2coloridx(avg_grp, 20)

    if title_style == "simple":
        ax.set_title(simple_title, fontsize=8)
    else:
        # psths whose avg_grp is NaN are not averaged, so they are not counted
        used = {n: p for i, (n, p) in enumerate(zip(names, psth_list))
                if avg_grp is None or not np.isnan(avg_ginfo.grp_idx[i])}
        # one title artist, so a caller's later ax.set_title() replaces both lines
        ax.set_title(f"{_counts_title(used)}\n{simple_title}", fontsize=8)
        # keep _atitle (data tags) clear of the second title line
        ax._atitle_n = max(getattr(ax, "_atitle_n", 0), 1)

    if individual_events is None:
        individual_events = individual_psths
    elif individual_events and not individual_psths:
        raise ValueError("individual_psths should be on to see individual_events")

    if plot_type == "line" and individual_psths:
        tmp_header = (event_header if event_header else None) if individual_events else None
        for i_r, p in enumerate(psth_list):
            n_before = len(ax.lines)
            plot_psma(
                p,
                eb_type="none",
                cmap=_brighter3(line_color),
                ax=ax,
                mark_diff=mark_diff,
                base_lim=base_lim,
                event_header=tmp_header,
                subsample_x=subsample_x,
                show_legend=False,
                grp_xlim=grp_xlim,
                tag_grp=tag_grp,
                auto_filter_x=auto_filter_x,
            )
            if avg_grp is not None and not np.isnan(avg_ginfo.grp_idx[i_r]):
                # MATLAB: set(tmp, 'color', avg_grp_cmap(avg_grp_idx(iR),:))
                for ln in ax.lines[n_before:]:
                    ln.set_color(avg_ginfo.cmap[int(avg_ginfo.grp_idx[i_r]) - 1])

    comb_means = np.full((n_psth * n_grp, x.size), np.nan)
    comb_pbasediff = np.full((n_psth * n_grp, x.size), np.nan)
    comb_grp = np.full(n_psth * n_grp, np.nan)
    for i, p in enumerate(psth_list):
        row = slice(i * n_grp, (i + 1) * n_grp)
        tmp_mean = np.asarray(p.mean, dtype=float)
        if norm_method == "none":
            comb_means[row, :] = tmp_mean
        elif norm_method == "max":
            comb_means[row, :] = tmp_mean / np.percentile(tmp_mean[~np.isnan(tmp_mean)], 97, method="hazen")
        elif norm_method == "zscore_eachgrp":
            warnings.warn("zscore_eachgrp has not used yet. it needs confirmation.")
            comb_means[row, :] = (tmp_mean - np.nanmean(tmp_mean, axis=1, keepdims=True)) / np.nanstd(
                tmp_mean, axis=1, ddof=1, keepdims=True)
        elif norm_method == "zscore":
            comb_means[row, :] = (tmp_mean - np.nanmean(tmp_mean)) / np.nanstd(tmp_mean, ddof=1)
        else:  # 'roc'
            comb_means[row, :] = p.roc
        if p.pBaseDiff is not None:
            pb = np.atleast_2d(np.asarray(p.pBaseDiff, dtype=float))
            if pb.shape[1] != x.size:
                raise ValueError(f"combined time points in comb_pBaseDiff ({x.size}) is different from "
                                 f"[{names[i]}] time points({pb.shape[1]})")
            comb_pbasediff[row, :] = pb
        comb_grp[row] = np.arange(1, n_grp + 1) if grp_order_only else p.gname

    if avg_grp is not None:
        # plot_mpsths.m:214-221
        if comb_means.shape[0] != avg_grp.shape[0]:
            raise AssertionError(f"# of combined mean ({comb_means.shape[0]}) should match # of avg_grp ({avg_grp.shape[0]})")
        comb_grp = avg_grp[:, 0] if avg_grp.shape[1] == 1 else avg_grp
        line_color = avg_ginfo.cmap

    if smooth_win:
        # MATLAB conv2(comb_means, ones(1, w)/w, 'same'): NaNs propagate
        k = np.ones(int(smooth_win)) / smooth_win
        comb_means = np.vstack([_conv_same(r, k) for r in comb_means])

    if base_lim is not None and not any(np.isnan(base_lim)):
        lo, hi = base_lim
        b_win = (x >= lo) & (x < hi)
        with np.errstate(invalid="ignore"):
            base_rate = np.nanmean(comb_means[:, b_win], axis=1)
        comb_means = comb_means - base_rate[:, None]

    # paired between sessions, every timepoint (plot_mpsths.m:239-240)
    avg_psth = compute_avggrp(x, comb_means, comb_grp, grp_lim=grp_lim, test_diff=test_diff, test_bin=1,
                              x_base=x_base, test_type=test_type, btw_grp_test="paired")

    for p in psth_list:
        if p.ginfo is not None:
            avg_psth.ginfo = p.ginfo
            break

    avg_psth.event = get_mpsths_events(psths, event_header=event_header, check_event_timing=check_event_timing)

    if plot_type == "line":
        plot_psma(
            avg_psth,
            eb_type=errbar_type,
            cmap=line_color,
            ax=ax,
            show_legend=show_legend,
            event_header=event_header,
            subsample_x=subsample_x,
            grp_xlim=grp_xlim,
            mark_diff=mark_diff,
            tag_grp=tag_grp,
            y_sigmark=y_sigmark,
            legend_gnum=legend_gnum,
            auto_filter_x=auto_filter_x,
            color_event_by_grp=color_event_by_grp,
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
        if sort_by_grp:
            order = np.lexsort((np.arange(n_row), np.where(np.isnan(grp_idx), np.inf, grp_idx)))
        else:
            order = np.arange(n_row)
        plot_continuous_array(avg_psth.x, avg_psth.rate_rsp[order, :], grp_idx[order], skip_nan=True, ax=ax)
        if title_style == "detail":
            # the image has its own 'N=' title (as in MATLAB); keep the counts above it
            ax.set_title(f"{_counts_title(used)}\n{ax.get_title()}", fontsize=8)

        if event_header and avg_psth.event:
            cols = [event_header] if isinstance(event_header, str) else list(event_header)
            cols = [c for c in cols if c in avg_psth.event]
            if cols:
                events_ms = np.column_stack([avg_psth.event[c] * 1000.0 for c in cols])
                n_g = events_ms.shape[0]
                plot_events_on_psth(ax, events_ms, np.zeros(n_g), np.arange(1, n_g + 1), cols)

        ax.set_ylabel("Neuron #")
        ax.set_xlabel("Time (s)")

    if pct_basediff:
        # plot_mpsths.m:301-304: superimpose_axes() then plot on the new
        # right-hand axes (MATLAB divides by all rows, NaN rows included)
        ax2 = ax.twinx()
        with np.errstate(invalid="ignore"):
            ax2.plot(x, np.sum(comb_pbasediff < 0.05, axis=0) / comb_pbasediff.shape[0])
        ax2.set_xlim(ax.get_xlim())

    return avg_psth, psths


def _conv_same(v, k):
    """MATLAB conv(v, k, 'same') for 1D v (central part, size of v)."""
    full = np.convolve(v, k)
    start = k.size // 2  # 1-based ceil((nk-1)/2)+1
    return full[start:start + v.size]


# --- plot_mpsth_xneuron.m -------------------------------------------------


def plot_mpsth_xneuron(
    cpsth: dict,
    *,
    event_header=None,
    errbar_type: str = "none",
    n_col: int | None = None,
    n_row: int | None = None,
    xl=None,
    plot_type: str = "psth",
    cmap=None,
    smooth_win=None,
    x_ref=0.0,
    y_ref=np.nan,
    fig_title: str = "",
    **unported,
):
    """Port of libtimeseries/plot_mpsth_xneuron.m. `plot_type='psth'`
    (default) draws mean+/-SEM per panel; `'both'` draws each psth's trials
    (raster) above its psth through plot_timecourse(use_this_psth=psth),
    needing `rate_rsp`. The MATLAB options in
    _UNPORTED_PLOT_MPSTH_XNEURON_OPTIONS raise.

    Same option names/defaults as MATLAB: `cmap` (see colors.resolve_cmap,
    like plot_mpsths), `x_ref`/`y_ref` (draw_refs; NaN = no line),
    `fig_title`. `smooth_win` is accepted but has no effect, exactly as in
    MATLAB (plot_psma.m's smoothing code is commented out). Like MATLAB the
    legend is kept only on the first and last panel, and the title is
    `<data title> / <group labels>`.
    """
    import matplotlib.pyplot as plt

    from ._unported import raise_if_unported

    raise_if_unported("plot_mpsth_xneuron", unported, _UNPORTED_PLOT_MPSTH_XNEURON_OPTIONS)
    if plot_type not in ("psth", "both"):
        raise ValueError(f"Unknown plot_type: {plot_type}")
    del smooth_win  # no-op in MATLAB too (plot_psma.m:90-91 commented out)

    names, psth_list = sort_psth_structs(cpsth)
    n_f = len(names)
    if n_row is None and n_col is None:
        n_row = n_f
        n_col = 1
    elif n_row is None:
        n_row = int(np.ceil(n_f / n_col))
    elif n_col is None:
        n_col = int(np.ceil(n_f / n_row))

    if plot_type == "both":
        # setpanel/gnp: column-major panels; a new figure every n_row*n_col
        n_page = n_row * n_col
        figs = []
        cells = []
        for k in range(n_f):
            if k % n_page == 0:
                figs.append(plt.figure(figsize=(4 * n_col, 4 * n_row)))
                gs = figs[-1].add_gridspec(n_row, n_col)
            j = k % n_page
            cells.append((figs[-1], gs[j % n_row, j // n_row]))
        fig = figs[0]
        axes_flat = np.empty(max(n_f, 1), dtype=object)
    else:
        fig, axes = plt.subplots(n_row, n_col, figsize=(4 * n_col, 2.2 * n_row), squeeze=False, sharex=True)
        axes_flat = axes.ravel()
    if fig_title:
        fig.suptitle(fig_title)

    data_titles = set_mpsth_titles(names)

    for i, (name, p) in enumerate(zip(names, psth_list)):
        if plot_type == "both":
            # plot_mpsth_xneuron.m:105-109: raster + psth in the panel
            # (generate_axis split_v [0.7 0.3])
            f_i, cell = cells[i]
            sub = cell.subgridspec(2, 1, height_ratios=[0.7, 0.3], hspace=0.05)
            ax_r, ax_p = f_i.add_subplot(sub[0]), f_i.add_subplot(sub[1])
            with contextlib.redirect_stdout(io.StringIO()):
                res = plot_timecourse("stream", None, None, None, None, use_this_psth=p, ax_raster=ax_r,
                                      ax_psth=ax_p, errbar_type="patch")
            if not (i == 0 or i == n_f - 1) and ax_p.get_legend() is not None:
                ax_p.get_legend().remove()
            axes_flat[i] = ax_r
            ax = ax_r
            psth_list[i] = res.psth
        else:
            ax = axes_flat[i]
            n_g = p.mean.shape[0] if p.mean is not None and p.mean.ndim == 2 else None
            line_cmap = resolve_cmap(n_g, cmap) if (cmap is not None and n_g) else None
            plot_psma(p, eb_type=errbar_type, cmap=line_cmap, ax=ax, event_header=event_header,
                      show_legend=(i == 0 or i == n_f - 1))
        if x_ref is not None and not np.isnan(x_ref):
            ax.axvline(x_ref, color="k", linestyle=":", linewidth=0.5)
        if y_ref is not None and not np.isnan(y_ref):
            ax.axhline(y_ref, color="k", linestyle=":", linewidth=0.5)
        if xl is not None:
            ax.set_xlim(xl)
        ax.set_title(_xneuron_title(data_titles[i], p), fontsize=8)

    if plot_type == "both":
        fig._pylibkm_pages = figs  # every page (MATLAB: one figure per gnp page)
    if plot_type != "both":
        for ax in axes_flat[n_f:]:
            ax.axis("off")
        fig.tight_layout()
    return fig, axes_flat[:n_f], names, psth_list


def _xneuron_title(data_title: str, psth) -> str:
    """plot_mpsth_xneuron.m's title: ginfo.sParams, else 'lbl1,lbl2,', with
    a line break when that part is longer than 12 chars."""
    gi = getattr(psth, "ginfo", None)
    ctr = ""
    if gi is not None:
        sp = gi.get("sParams") if isinstance(gi, dict) else getattr(gi, "sParams", None)
        if sp is not None:
            ctr = str(sp)
        else:
            lbl = gi.get("grp_label") if isinstance(gi, dict) else getattr(gi, "grp_label", None)
            if lbl is not None:
                ctr = "".join(f"{l}," for l in np.atleast_1d(lbl))
    sep = " / \n" if len(ctr) > 12 else " / "
    return f"{data_title}{sep}{ctr}"


def plot_mpsth_xneuron_trials(cpsth: dict, *, errbar_type: str = "none", xl=None, event_header=None,
                              n_row=None, n_col=None, plot_type: str = "psth", trial_lim=None):
    """Port of plot_mpsth_xneuron_trials.m. One panel per psth, sorted by
    unit key, titled `<name> / <group labels>` like MATLAB. `plot_type`
    'psth' (default) or 'both' (trial raster + psth via plot_timecourse's
    use_this_psth; with 'both' the returned psths are the recomputed ones,
    like MATLAB's cPSTH output, and `trial_lim` = [first, last] (1-based)
    sets every other trial's grp to NaN first).
    Returns (fig, axes, psths dict in sorted order)."""
    if plot_type not in ("psth", "both"):
        raise ValueError(f"Unknown plot_type: {plot_type}")
    if plot_type == "both":
        import copy

        cpsth = dict(cpsth)
        for k, p in cpsth.items():
            if getattr(p, "rate_rsp", None) is None or np.size(p.rate_rsp) == 0:
                raise ValueError("psth.rate_rsp is not valid")
            if trial_lim is not None:
                p = copy.copy(p)
                g = np.array(p.grp, dtype=float)
                keep = np.zeros(g.shape[0], dtype=bool)
                keep[int(trial_lim[0]) - 1:int(trial_lim[1])] = True
                g[~keep] = np.nan
                p.grp = g
                cpsth[k] = p
    fig, axes, names, psth_list = plot_mpsth_xneuron(cpsth, event_header=event_header, errbar_type=errbar_type,
                                                    n_row=n_row, n_col=n_col, xl=xl, plot_type=plot_type)
    titles = set_mpsth_titles(names)
    for ax, t, p in zip(axes, titles, psth_list):
        gi = getattr(p, "ginfo", None)
        labels = None
        if isinstance(gi, dict):
            labels = gi.get("sParams") or gi.get("grp_label")
        elif gi is not None:
            labels = getattr(gi, "sParams", None) or getattr(gi, "grp_label", None)
        ctr = labels if isinstance(labels, str) else ("".join(f"{s}," for s in np.atleast_1d(labels)) if labels is not None else "")
        ax.set_title(t + " / " + ("\n" if len(ctr) > 12 else "") + ctr, fontsize=8)
        ax.set_gid(re.sub(r"e[0-9]*u[0-9]*", "", t))
    return fig, axes, dict(zip(names, psth_list))


def resample_psths(cpsth: dict, n_grps, *, grp_xlim=None, shuffled_pick: bool = False, estimator: str = "zscore",
                   ax=None, rng=None, plot: bool = True, event_header=None, base_sub_win=None,
                   test_diff: bool = False, split_v=(0.7, 0.3), debug: bool = False, func=None,
                   cmap=None):
    """Port of resample_psths.m: build a pseudo-population by resampling
    trials from each psth's `rate_rsp` (sample_trials_psth, `n_grps` trials
    per group), summing across psths (all-NaN stays NaN) and z-scoring
    (estimator 'zscore', MATLAB nanstd = ddof 1) or not ('sum').

    Returns (ax, pop_psth, c_missing). As in MATLAB, the resampled trials
    go through plot_timecourse(use_this_psth=...) with adjust_clim 0.5,
    valid_x_crit 0.98, `grp_xlim`, `base_sub_win` and `test_diff`, which
    draws the raster and the mean+/-SEM psth and returns pop_psth; then the
    median event times (get_mpsths_events) are drawn on the psth for
    `event_header` and stored in pop_psth.event, and ginfo is copied from
    the first valid psth. Draws come from numpy's RNG, not MATLAB's.

    `ax`: None (new figure), a (raster, psth) axes pair, or one Axes whose
    box is split vertically by `split_v` (MATLAB's parent_panel). `ax`
    returned is (ax_raster, ax_psth), or None with plot=False.
    `debug` shows each psth's resampled trials (MATLAB's debug figure,
    one image per psth on a single figure). `func` is accepted and unused,
    like MATLAB (resample_psths.m sets it to @nansum and never reads it).
    """
    from types import SimpleNamespace

    from .plot_timecourse import plot_timecourse
    from .psth_ops import sample_trials_psth

    rng = np.random.default_rng(rng)
    n_grps = np.atleast_1d(n_grps)
    names = list(cpsth)
    x = None
    for n in names:
        p = cpsth[n]
        if np.size(p.gname) != n_grps.size:
            raise ValueError(f"# of groups in psth {n} ({np.size(p.gname)}) is not same as argument ({n_grps.size})")
        px = np.asarray(p.x, dtype=float).ravel()
        x = px if x is None else np.intersect1d(x, px)
        if grp_xlim is not None:
            g = np.asarray(grp_xlim, dtype=float)
            if not (px.min() <= g.min() and px.max() >= g.max()):
                warnings.warn(f"{n} range is not a subset of grp_xlim")
    xl = (x.min(), x.max())
    rsps, grp, c_missing, n_valid = [], None, [], 0
    for n in names:
        _x, r, g = sample_trials_psth(cpsth[n], n_grps, xl, shuffled_pick, rng=rng)
        rsps.append(np.asarray(r, dtype=float))
        if debug:
            import matplotlib.pyplot as plt

            plt.figure()
            plt.imshow(np.asarray(r, dtype=float), aspect="auto",
                       extent=(float(np.min(_x)), float(np.max(_x)), len(r), 0))
            plt.axvline(0, color="k")
            plt.title(f"Resampled from {n}")
        grp = np.asarray(g, dtype=float)
        if np.all(np.isnan(grp)):
            print(f"{n} rate_rsp is empty")
            c_missing.append(n)
        else:
            n_valid += 1
    ar = np.stack(rsps, axis=2)
    total = np.nansum(ar, axis=2)
    total[np.all(np.isnan(ar), axis=2)] = np.nan
    if estimator == "zscore":
        rate = (total - np.nanmean(total)) / np.nanstd(total, ddof=1)
    elif estimator == "sum":
        rate = total
    else:
        raise ValueError(f"Unknown estimator: {estimator}")

    all_psth = SimpleNamespace(x=x, rate_rsp=rate, grp=grp)
    first = next((cpsth[n] for n in names if n not in c_missing), None)
    event = get_mpsths_events(cpsth)

    if plot:
        import matplotlib.pyplot as plt

        if ax is None:
            _, ax = plt.subplots(2, 1, gridspec_kw={"height_ratios": list(split_v)})
        elif not isinstance(ax, (tuple, list, np.ndarray)):
            ax = _split_axes_v(ax, split_v)
        ax_raster, ax_psth = ax
        plot_type = "both"
    else:
        ax_raster = ax_psth = None
        plot_type = "none"

    with contextlib.redirect_stdout(io.StringIO()):
        res = plot_timecourse(
            "stream", np.arange(1, 101), 10 * np.ones(grp.size), 0, 10, grp, use_this_psth=all_psth,
            test_diff=test_diff, grp_xlim=grp_xlim, adjust_clim=0.5, valid_x_crit=0.98,
            base_sub_win=base_sub_win, ax_raster=ax_raster, ax_psth=ax_psth, plot_type=plot_type,
            # cmap: the explicit stand-in for MATLAB's global gP.cmap (see resolve_cmap)
            cmap=None if cmap is None else resolve_cmap(int(np.unique(grp[~np.isnan(grp)]).size), cmap),
        )
    pop = res.psth

    if plot:
        ax_raster.set_title(f"{ax_raster.get_title()}\nResample from {n_valid}/{len(names)} psths".lstrip("\n"),
                            fontsize=8)
        ax_psth.set_ylabel(estimator)
        if event_header and event:
            cols = [event_header] if isinstance(event_header, str) else list(event_header)
            cols = [c for c in cols if c in event]
            if cols:
                ev = np.column_stack([np.asarray(event[c], dtype=float) * 1000.0 for c in cols])
                plot_events_on_psth(ax_psth, ev, np.zeros(ev.shape[0]), np.arange(1, ev.shape[0] + 1), cols)
        ax = (ax_raster, ax_psth)
    else:
        ax = None

    pop.event = event
    if first is not None and getattr(first, "ginfo", None) is not None:
        pop.ginfo = first.ginfo
    return ax, pop, c_missing


def _split_axes_v(ax, split_v=(0.7, 0.3)):
    """Replace `ax` by two stacked axes in its box (top: split_v[0] of the
    height), the stand-in for plot_timecourse.m's generate_axis on a
    parent panel. Returns (top, bottom)."""
    fig = ax.figure
    x0, y0, w, h = ax.get_position().bounds
    ax.remove()
    h_top = h * split_v[0]
    top = fig.add_axes((x0, y0 + h - h_top, w, h_top))
    bottom = fig.add_axes((x0, y0, w, h - h_top), sharex=top)
    return top, bottom


# --- remove_empty.m / cell2psths.m / combine_psth_trials.m ---------------


def remove_empty(cpsth: dict) -> dict:
    """Port of remove_empty.m, struct branch only -- the cell-array branch
    has no equivalent here (Python's dict[str, Psth] representation has no
    "empty cell" concept to drop; a caller with a list of possibly-None
    psths should filter it directly)."""
    return {k: v for k, v in cpsth.items() if v is not None}


def cell2psths(names: list[str], psths: list) -> dict:
    """Port of cell2psths.m, 1D-list case only -- MATLAB's own docstring
    flags its 2D-table input case as lossy/order-losing, and no real
    caller in this port ever hits it (plot_multiple_psths.m/
    plot_mpsths_foreach.m always pass parallel 1D lists)."""
    if len(names) != len(psths):
        raise ValueError(f"size of psths ({len(psths)}) and names ({len(names)}) should match")

    out: dict = {}
    for name, p in zip(names, psths):
        if p is None:
            continue
        if not name:
            warnings.warn("name is empty for a psth entry. psth will not be assigned")
            continue
        if name in out:
            raise ValueError(f"cell2psths: redundant name ({name}) found")
        out[name] = p
    return out


def combine_psth_trials(cpsth: dict, x=None, n_grp: int | None = None, adjust_x_anyway: bool = False):
    """Port of combine_psth_trials.m, scoped to what plot_combined_psth_raws's
    real callers exercise -- the per-psth line-plotting branch
    (plot_type='line' and individual_psths=1, never set by any real
    caller found) isn't ported. Returns (x, rate_rsp, borders): the 4th
    MATLAB output (TrTimePsth) isn't used by any real caller either.

    x=None (the common case: every real caller omits it) auto-computes x
    as the intersection of every psth's own x -- which guarantees every
    psth trims cleanly via adjust_psth_range's ordinary (non-"anyway")
    subset branch, since the intersection is by construction a subset of
    each psth's x.
    """
    if not cpsth:
        return np.array([]), np.zeros((0, 0)), np.array([])

    _, psth_list = sort_psth_structs(cpsth)
    psth_list = [p for p in psth_list if p is not None]
    if not psth_list:
        return np.array([]), np.zeros((0, 0)), np.array([])

    n_psth = len(psth_list)

    if x is not None:
        x = np.asarray(x, dtype=float)
        if x.size == 2:
            step = psth_list[0].resample_bin / 1000
            x = np.arange(x[0], x[1] + step / 2, step)
        auto_x = False
    else:
        x = psth_list[0].x
        auto_x = True

    n_grps_psths = np.array([p.mean.shape[0] for p in psth_list], dtype=float)
    if auto_x:
        for p in psth_list:
            x = np.intersect1d(x, p.x)

    if n_grp is None:
        vals, counts = np.unique(n_grps_psths, return_counts=True)
        n_grp = vals[np.argmax(counts)]

    new_psths = []
    b_valid = np.zeros(n_psth, dtype=bool)
    for i, p in enumerate(psth_list):
        new_p, matched = adjust_psth_range(x, p, adjust_x_anyway)
        new_psths.append(new_p)
        if n_grps_psths[i] == n_grp and matched:
            b_valid[i] = True

    if not b_valid.any():
        return np.array([]), np.zeros((0, x.size)), np.array([])

    rate_rsp = np.concatenate([p.rate_rsp for p in new_psths], axis=0)
    borders = np.cumsum([p.rate_rsp.shape[0] for p in new_psths])[:-1].astype(float)

    return x, rate_rsp, borders


# --- plot_multiple_psths.m / plot_mpsths_foreach.m ------------------------


def plot_multiple_psths(cpsth: list, c_unitkey: list[str], **kwargs):
    """Port of plot_multiple_psths.m: thin forwarding shim (cell2psths +
    plot_mpsths)."""
    psths = cell2psths(c_unitkey, cpsth)
    return plot_mpsths(psths, **kwargs)


def plot_mpsths_foreach(psths: dict, foreach: str, *, n_row: int | None = None, n_col: int | None = None, **kwargs):
    """Port of plot_mpsths_foreach.m: split psths into subsets by subject
    or session, call plot_mpsths (one overlaid average-PSTH plot per
    subset, all sharing a single ax -- see plot_mpsths) for each."""
    import matplotlib.pyplot as plt

    from libpopulation.plotting import _atitle

    if not psths:
        return None, [], []

    flist, cpsth_list = sort_psth_structs(psths)
    ukey = str2unitkey5(flist)

    if foreach in ("subject", "mid"):
        col, prefix = 0, "m"
    elif foreach in ("session", "sid"):
        col, prefix = 1, "s"
    else:
        raise ValueError(f"Unknown foreach option: {foreach}")

    unq = np.unique(ukey[:, col])
    c_psths = []
    c_title = []
    for val in unq:
        mask = ukey[:, col] == val
        names = [n for n, m in zip(flist, mask) if m]
        sub_psths = [p for p, m in zip(cpsth_list, mask) if m]
        c_psths.append(cell2psths(names, sub_psths))
        c_title.append(f"{prefix}{int(val)}")

    n_f = len(c_psths)
    if n_row is None and n_col is None:
        n_row = n_f
        n_col = 1
    elif n_row is None:
        n_row = int(np.ceil(n_f / n_col))
    elif n_col is None:
        n_col = int(np.ceil(n_f / n_row))

    kwargs.setdefault("title_style", "simple")  # small panels: short title
    fig, axes = plt.subplots(n_row, n_col, figsize=(5 * n_col, 2.5 * n_row), squeeze=False)
    axes_flat = axes.ravel()

    for i in range(n_f):
        plot_mpsths(c_psths[i], ax=axes_flat[i], **kwargs)
        _atitle(axes_flat[i], c_title[i])

    for ax in axes_flat[n_f:]:
        ax.axis("off")

    fig.tight_layout()
    return fig, list(axes_flat[:n_f]), c_title


# --- plot_combined_psth_raws.m ---------------------------------------------
# Lives here (not plot_timecourse.py, despite plotting per-session rasters
# via image_continuous_array) because population.py already imports from
# plot_timecourse.py -- putting it there would be a circular import.


def plot_combined_psth_raws(st: dict, *, combine_raws: bool = True, fig_title: str | None = None, ax=None):
    """Port of plot_combined_psth_raws.m. Real callers found
    (pop_DA_GCaMP_ramping.m, pop_DASensor_ramping.m) always pass
    combine_raws=0 -- the per-session-grid branch below (image_continuous_array),
    not this function's own default (combine_raws=1, a single combined
    imagesc via combine_psth_trials, which has no confirmed real caller
    of its own -- see CLAUDE.md).
    """
    import matplotlib.pyplot as plt

    st = remove_empty(st)

    if combine_raws:
        x, comb_rsp, borders = combine_psth_trials(st)
        if ax is None:
            _, ax = plt.subplots()
        im = ax.imshow(
            comb_rsp,
            aspect="auto",
            extent=[x[0], x[-1], comb_rsp.shape[0] + 0.5, 0.5],
            cmap=get_parula_cmap(),
            interpolation="nearest",
        )
        # draw_refs(0, NaN, borders): x_ref=NaN skips the vline, one hline per border.
        for b in borders:
            ax.axhline(b + 0.5, color="k", linewidth=0.5)
        plt.colorbar(im, ax=ax)
        return ax

    names = list(st.keys())
    n_psth = len(names)
    fig, axes = plt.subplots(n_psth, 1, figsize=(6, 2.5 * n_psth), squeeze=False)
    axes_flat = list(axes[:, 0])
    if fig_title:
        fig.suptitle(fig_title)

    for name, ax_i in zip(names, axes_flat):
        p = st[name]
        image_continuous_array(p.x, p.rate_rsp, None, ax=ax_i, skip_nan=True, show_colorbar=True)
        # plot_combined_psth_raws.m overrides image_continuous_array's own
        # (skip-nan-adjusted) ylim with the full trial count, reversed
        # (MATLAB's axis(ax,'ij') applied after setting ylim=[0 n_trial]).
        ax_i.set_xlim(p.x.min(), p.x.max())
        ax_i.set_ylim(p.rate_rsp.shape[0], 0)
        ax_i.set_ylabel(name)

    fig.tight_layout()
    return fig, axes_flat


# --- plot_mpsths_table.m ----------------------------------------------------


def plot_mpsths_table(
    tb,
    data_tags,
    *cpsths: dict,
    n_row: int | None = None,
    n_col: int | None = None,
    event_header=None,
    check_ginfo: bool = True,
    individual_psths: bool = True,
    exact_match: bool = False,
    y_labels: list[str] | None = None,
    homogenize: bool = True,
    subsample_x: int = 1,
    x=None,
    uk_filter=None,
    base_sub_win=None,
    v_col=None,
    cmap=None,
):
    """Port of plot_mpsths_table.m: a battery of average PSTHs, one column
    per data tag (`data_tags`), one row per psth dict in `cpsths` (e.g.
    lick/locomotion/neuron). Params not exercised by any real caller
    found (`test_diff`/`mark_diff`/`smooth_win`/`check_event_timing`/
    `grp_order_only`/`filter_grp`) are not implemented -- see CLAUDE.md.

    Python signature takes the psth dicts as explicit `*cpsths` positional
    args, replacing MATLAB's `cellfun(@isstruct, varargin)`
    struct-detection-from-varargin hack -- Python has no equivalent
    ambiguity to resolve.

    MATLAB's `setpanel`/`gnp` auto-paginate into a new figure every
    `n_row*n_col` tags once the initial grid fills up (its own docstring:
    "If the data_tag becomes too long, it will automatically create a new
    figure") -- replicated directly as one matplotlib figure per page.

    Known return-value quirk, replicated exactly (not a bug to fix): real
    MATLAB's `avg_psths{iP}`/`psths{iP}` are indexed only by plot-type
    (`iP`), reassigned on every tag (`iT`) iteration -- so the returned
    cell arrays only ever reflect the *last* tag processed, not all of
    them. `LIM_LICK`/`LIM_SPD`/`LIM_PM`-style y-axis limits are applied by
    the *caller* in real MATLAB (via `findobj(0,'tag','plot1')` etc.,
    after the fact, across potentially multiple `plot_mpsths_table` calls)
    -- not inside this function; use the returned `axes` array (row `iP`
    = one psth type) the same way.

    `v_col` ([n_plots], real MATLAB's `panel` 'v'-pack relative-height
    weights, e.g. `[1/4, 1/4, 1/3]` -- confirmed via source read that
    these need not sum to 1, just relative weights) sets each page's
    per-row height ratio via matplotlib's `gridspec_kw={"height_ratios":
    ...}`, the direct equivalent.

    Returns (figs, axes, avg_psths, psths): `figs` is the list of page
    figures, `axes` is a `[n_plots, n_tag]` object array, `avg_psths`/
    `psths` are `[n_plots]` lists (last tag only, per the quirk above).

    `cmap` is passed straight through to each inner `plot_mpsths` call --
    see its docstring (the explicit-parameter equivalent of a real
    caller's script-global `gP.cmap`, e.g. `gP.cmap = gP.cs.autumn`).
    """
    import matplotlib.pyplot as plt

    from libbigtable.tabular_dataset import get_datanames
    from libpopulation.plotting import _atitle

    if isinstance(data_tags, str):
        data_tags = [data_tags]
    n_plots = len(cpsths)
    errbar_type = "none" if individual_psths else "patch"

    if base_sub_win is not None:
        base_sub_win = np.atleast_2d(base_sub_win)
        if base_sub_win.shape[0] != n_plots:
            raise ValueError(f"# of plots ({n_plots}) and # of rows of base_sub_win ({base_sub_win.shape[0]}) should match")
    if y_labels is not None and len(y_labels) != n_plots:
        raise ValueError(f"# of y label should match # of distinct psths ({n_plots})")
    if v_col is not None:
        v_col = [float(v) for v in v_col]
        if len(v_col) != n_plots:
            raise ValueError(f"v_col should have same # of elements as # of plots ({n_plots})")

    n_tag = len(data_tags)
    n_col_eff = n_col or n_tag
    n_row_eff = n_row or 1
    page_size = n_row_eff * n_col_eff

    axes = np.full((n_plots, n_tag), None, dtype=object)
    avg_psths: list = [None] * n_plots
    psths_out: list = [None] * n_plots
    figs = []

    gridspec_kw = {"height_ratios": v_col} if v_col is not None else None
    for page_start in range(0, n_tag, page_size):
        tags_page = data_tags[page_start : page_start + page_size]
        fig, page_axes = plt.subplots(
            n_plots, len(tags_page), figsize=(4 * len(tags_page), 2.2 * n_plots), squeeze=False,
            gridspec_kw=gridspec_kw,
        )
        figs.append(fig)

        for j, tag in enumerate(tags_page):
            i_t = page_start + j
            print(f"retrieve datanames using {tag} ...")
            dname, _mids, _sids = get_datanames(tb, tag, exact_match=exact_match)

            for i_p in range(n_plots):
                ax = page_axes[i_p, j]
                axes[i_p, i_t] = ax

                if not dname:
                    warnings.warn(f"No datanames from tag {tag}")
                    continue

                basewin = base_sub_win[i_p, :] if base_sub_win is not None else None
                filt_psth, _ = filter_psth(cpsths[i_p], dname, uk_filter, verbose=True)
                if not filt_psth:
                    continue

                avg_psth, psths = plot_mpsths(
                    filt_psth,
                    ax=ax,
                    individual_psths=individual_psths,
                    errbar_type=errbar_type,
                    x=x,
                    show_legend=(i_p == 0),
                    event_header=event_header,
                    base_lim=basewin,
                    check_ginfo=check_ginfo,
                    homogenize=homogenize,
                    subsample_x=subsample_x,
                    cmap=cmap,
                )
                avg_psths[i_p] = avg_psth
                psths_out[i_p] = psths

                if i_p == 0:
                    # unlike MATLAB's default TeX-interpreter titles (where a
                    # bare "_" triggers subscripting, hence real MATLAB's own
                    # underscore-escaping), matplotlib's plain (non-mathtext)
                    # ax.annotate text has no such special-casing -- escaping
                    # here would render a literal backslash instead.
                    _atitle(ax, tag)
                if i_p != n_plots - 1:
                    ax.set_xticklabels([])
                if i_t == 0 and y_labels is not None:
                    label = y_labels[i_p]
                    ax.set_ylabel(label)
                    if label.lower() == "lick":
                        ax.set_ylim(0, 16)
                        ax.set_yticks(np.arange(0, 17, 8))
                        ax.set_ylabel("Lick (licks/s)")
                    elif label.lower() in ("speed", "loc", "spd"):
                        ax.set_ylim(0, 30)
                        ax.set_yticks(np.arange(0, 31, 15))
                        ax.set_ylabel("Speed (cm/s)")

        fig.tight_layout()

    return figs, axes, avg_psths, psths_out


# --- unitkey2str.m / grp_psth_structs.m / plot_mpsth_xgrp.m -------------


def _mat_d(v) -> str:
    """MATLAB sprintf('%d', v) for the values unit keys hold."""
    v = float(v)
    if np.isnan(v):
        return "NaN"
    if np.isinf(v):
        return "Inf" if v > 0 else "-Inf"
    return str(int(v)) if v == int(v) else f"{v:e}"


def unitkey2str(uk):
    """Port of libutil/unitkey2str.m (numeric-array input).

    Rows of 2/3/4/5 columns become 'm#s#', 'm#s#r#', 'm#s#r1e#u#' or
    'm#s#r#e#u#' (5 columns with NaN tid and uid -> 'm#s#r#'). NaN prints
    as 'NaN', as MATLAB's %d does. Always returns a list; MATLAB returns a
    bare string for a single row.
    """
    uk = np.atleast_2d(np.asarray(uk, dtype=float))
    nc = uk.shape[1]
    out = []
    for r in uk:
        d = [_mat_d(v) for v in r]
        if nc == 4:
            out.append(f"m{d[0]}s{d[1]}r1e{d[2]}u{d[3]}")
        elif nc == 5:
            if np.isnan(r[3]) and np.isnan(r[4]):
                out.append(f"m{d[0]}s{d[1]}r{d[2]}")
            else:
                out.append(f"m{d[0]}s{d[1]}r{d[2]}e{d[3]}u{d[4]}")
        elif nc == 3:
            out.append(f"m{d[0]}s{d[1]}r{d[2]}")
        elif nc == 2:
            out.append(f"m{d[0]}s{d[1]}")
        else:
            raise ValueError("Unknown key size")
    return out


_GRP_MASK = {
    "subject": [1, np.nan, np.nan, np.nan, np.nan],
    "session": [1, 1, np.nan, np.nan, np.nan],
    "sessiononly": [np.nan, 1, np.nan, np.nan, np.nan],
    "run": [1, 1, 1, np.nan, np.nan],
}


def grp_psth_structs(cpsth: dict, group_type: str, name_format: str = "unitkey5"):
    """Port of libtimeseries/grp_psth_structs.m.

    Splits a cPSTH dict by subject/session/sessiononly/run (anything else
    = per unit), using the unit-key columns the group type keeps. Returns
    (list of cPSTH dicts, one per group, each sorted like sort_psth_structs;
    group names). Groups are in sortrows order of the masked keys. Group
    names keep MATLAB's look, e.g. 'm27s10rNaN' for group_type='session'
    (unitkey2str on the NaN-masked key).

    MATLAB's `munique` (random-projection unique rows) is replaced by an
    exact np.unique over rows; the result is sorted afterwards either way.
    """
    if name_format != "unitkey5":
        raise ValueError(f"Unknown name format: {name_format}")
    names = list(cpsth.keys())
    keys = str2unitkey5(names)
    mask = np.asarray(_GRP_MASK.get(group_type, [1, 1, 1, 1, 1]), dtype=float)
    k = keys * mask
    k[np.isnan(k)] = -999.998
    unq = np.unique(k, axis=0)  # np.unique sorts rows lexicographically == sortrows
    grp_names = unitkey2str(unq * mask)

    groups = []
    for row in unq:
        sel = np.flatnonzero(np.all(k == row, axis=1))
        sub = {names[i]: cpsth[names[i]] for i in sel}
        s_names, s_psths = sort_psth_structs(sub, name_format)
        groups.append(dict(zip(s_names, s_psths)))
    return groups, grp_names


def plot_mpsth_xgrp(
    cpsth,
    *,
    group_type: str = "session",
    name_format: str = "unitkey5",
    plot_type: str = "line",
    individual_psths: bool = False,
    xl=None,
    gnames=None,
    cmap=None,
):
    """Port of libtimeseries/plot_mpsth_xgrp.m (axis_type='new' only).

    `cpsth` is a cPSTH dict (split with grp_psth_structs) or an already
    split list of dicts (MATLAB's cell input). One axis per group, stacked
    vertically, each drawn by plot_mpsths and titled '<group>, n=<#psths>'.
    Returns (fig, axes, gnames, groups).

    Not ported: `parent_ax` with axis_type 'add'/'attach' (overlay onto
    another figure's axes; no real caller uses it), `errbar_type`/
    `smooth_win` (accepted by MATLAB but never used), `set_two_ticks` for
    more than 30 groups. Like MATLAB, `gnames` given by the caller wins;
    with list input and no gnames they become 'G1'..'Gn'.
    """
    import matplotlib.pyplot as plt

    if isinstance(cpsth, dict):
        groups, auto_names = grp_psth_structs(cpsth, group_type, name_format)
    else:
        groups, auto_names = list(cpsth), []
    n_g = len(groups)
    if not gnames:
        gnames = auto_names or [f"G{i + 1}" for i in range(n_g)]

    fig, axes = plt.subplots(n_g, 1, figsize=(5, max(2.0, 1.8 * n_g)), squeeze=False, sharex=True)
    axes = axes.ravel()
    fig.suptitle(f"PSTHs gb {group_type}", fontsize=9)
    titles = set_mpsth_titles(gnames)

    for i_g, (ax, grp) in enumerate(zip(axes, groups)):
        plot_mpsths(grp, ax=ax, plot_type=plot_type, individual_psths=individual_psths, cmap=cmap)
        ax.axvline(0, color="k", linestyle=":", linewidth=0.5)
        if xl is not None:
            ax.set_xlim(xl)
        ax.set_title(f"{titles[i_g]} / , n={len(grp)}", fontsize=8)
        ax.set_gid(re.sub(r"e[0-9]*u[0-9]*", "", gnames[i_g]))  # MATLAB sets this as the axis Tag
    for ax in axes[1:-1]:
        ax.tick_params(labelbottom=False)
    axes[-1].set_xlabel("Time (s)")
    fig.tight_layout()
    return fig, axes, gnames, groups


# --- plot_psth_xcorr.m ---------------------------------------------------


def corr_pairwise(a):
    """MATLAB `corr(A, 'rows', 'pairwise')` (Pearson): column-by-column
    correlations, each pair using only rows where both are non-NaN.
    Returns (r, p), p from the usual t test (scipy pearsonr)."""
    from scipy.stats import pearsonr

    a = np.asarray(a, dtype=float)
    n = a.shape[1]
    r, p = np.full((n, n), np.nan), np.full((n, n), np.nan)
    for i in range(n):
        for j in range(i, n):
            ok = ~np.isnan(a[:, i]) & ~np.isnan(a[:, j])
            if ok.sum() < 2:
                continue
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                res = pearsonr(a[ok, i], a[ok, j])
            r[i, j] = r[j, i] = res[0]
            p[i, j] = p[j, i] = res[1] if i != j else 1.0  # MATLAB corr: p = 1 on the diagonal
    return r, p


def plot_psth_xcorr(cpsth: dict, *, grp=None, grp_lim: int = 20, individual_psth: bool = False):
    """Port of libtimeseries/plot_psth_xcorr.m: show many psths and their
    pairwise correlation matrix.

    Figure 1: the psths as an image (one row per psth, unsorted) and their
    average. Figure 2: Pearson correlation between every pair of psth means
    over time (`corr(..., 'rows', 'pairwise')`), with dotted lines between
    groups of `grp` when it is sorted.

    Returns (rF, pF, fig1, fig2). rF/pF match MATLAB.

    Both panels pass `avg_grp=grp`, `psth_sort_format='no_sort'` to
    plot_mpsths as MATLAB does (the lower one also `legend_gnum=1`,
    `auto_filter_x=0`). Difference: MATLAB
    errors when `grp` is not sorted (`grp_border` is never set); this port
    just draws no group lines.
    """
    import matplotlib.pyplot as plt

    names = list(cpsth)
    avg_grp = grp  # MATLAB's grp default is [], i.e. no grouping in plot_mpsths
    if grp is None:
        grp = np.ones(len(names))
    grp_idx = np.asarray(grp2coloridx(np.asarray(grp, dtype=float), grp_lim).grp_idx, dtype=float).ravel()
    if grp_idx.size != len(names):
        raise ValueError("group # should match # of psths")
    borders = np.array([])
    if np.array_equal(np.sort(grp_idx), grp_idx) or np.array_equal(np.sort(grp_idx)[::-1], grp_idx):
        borders = np.flatnonzero(np.abs(np.diff(grp_idx)) > 0) + 1  # MATLAB find() is 1-based

    fig1, (ax_img, ax_pop) = plt.subplots(2, 1, figsize=(6, 7), sharex=True)
    fig1.suptitle("XCorr psths", fontsize=9)
    plot_mpsths(cpsth, ax=ax_img, plot_type="image", check_ginfo=False, avg_grp=avg_grp, psth_sort_format="no_sort")
    ax_img.set_yticks(np.arange(len(names)))
    ax_img.set_yticklabels(names, fontsize=6)
    for b in borders:
        ax_img.axhline(b - 0.5, color="k", linestyle=":")
    plot_mpsths(cpsth, ax=ax_pop, individual_psths=individual_psth, check_ginfo=False, avg_grp=avg_grp,
                psth_sort_format="no_sort", legend_gnum=True, auto_filter_x=False)

    cc = np.vstack([np.atleast_2d(cpsth[n].mean) for n in names]).T
    r_f, p_f = corr_pairwise(cc)

    fig2, ax = plt.subplots(figsize=(5, 5))
    im = ax.imshow(r_f, cmap=get_parula_cmap(), aspect="equal", interpolation="nearest",
                   extent=(0.5, r_f.shape[1] + 0.5, r_f.shape[0] + 0.5, 0.5))
    for b in borders:
        ax.axvline(b + 0.5, color="k", linestyle=":")
        ax.axhline(b + 0.5, color="k", linestyle=":")
    fig2.colorbar(im, ax=ax)
    ax.set_title(f"Xcorr, comparing {r_f.shape[0]} entities", fontsize=8)
    return r_f, p_f, fig1, fig2
