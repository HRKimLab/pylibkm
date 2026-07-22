# Small numeric-grouping primitives used across libpopulation's plotting
# functions, replacing MATLAB Statistics Toolbox's grp2idx/grpstats (no
# direct scipy/numpy equivalent) -- see CLAUDE.md. Also cols2grp.m (a
# libutil.m function, not libpopulation, but a hard dependency of
# plot_bargrp/plot_barpair and used directly by demo_population_analysis_functions.m).
# is_sk_member.m/is_uk_member.m are real libpopulation files too, ported
# here for the same reason -- see CLAUDE.md.
from __future__ import annotations

import re
import warnings

import numpy as np


def cols2grp(*args) -> tuple[np.ndarray, np.ndarray]:
    """Port of libutil/cols2grp.m: transform paired (values, group_id)
    arguments from 2D-array format into stacked (col, grp) column-vector
    format. Accepts an even number of positional args:
    cols2grp(x1, ids1, x2, ids2, ...).

    Each xi is either a 2D array [n_obs, n_group] (reshaped into
    n_obs*n_group stacked rows, tagged by the corresponding idsi -- a
    per-column group id vector) or a 1D array (kept as-is, tagged with
    the scalar idsi repeated for every row).
    """
    if len(args) % 2 != 0:
        raise ValueError("cols2grp expects an even number of arguments (x, ids, x, ids, ...)")

    cols_list = []
    grp_list = []
    for i in range(0, len(args), 2):
        x = np.atleast_1d(np.asarray(args[i], dtype=float))
        ids = args[i + 1]
        if x.ndim == 2 and x.shape[1] > 1:
            ids = np.atleast_1d(np.asarray(ids, dtype=float))
            if ids.size != x.shape[1]:
                raise ValueError(f"# of columns in x ({x.shape[1]}) must match # of ids ({ids.size})")
            this_col = x.reshape(-1, order="F")
            this_grp = np.repeat(ids, x.shape[0])
        else:
            x = x.reshape(-1)
            this_col = x
            this_grp = np.full(x.shape, float(ids))
        cols_list.append(this_col)
        grp_list.append(this_grp)

    return np.concatenate(cols_list), np.concatenate(grp_list)


def grp2idx(grp) -> tuple[np.ndarray, np.ndarray]:
    """Numeric-only port of MATLAB Statistics Toolbox's grp2idx: 1-based
    group index (float, NaN preserved for NaN input) + ascending unique
    group values."""
    grp = np.atleast_1d(np.asarray(grp, dtype=float))
    valid = ~np.isnan(grp)
    uniq = np.unique(grp[valid])
    idx = np.full(grp.shape, np.nan)
    idx[valid] = np.searchsorted(uniq, grp[valid]) + 1.0
    return idx, uniq


def grpname(uniq: np.ndarray) -> list[str]:
    """MATLAB's grpstats(..., 'gname') for numeric groups: %g-formatted
    strings of the unique group values, ascending."""
    return [f"{v:g}" for v in uniq]


def grpstats(y, grp, stat):
    """Numeric-only port of MATLAB Statistics Toolbox's grpstats, for the
    subset of statistics libpopulation's functions actually use: 'mean',
    'sem', 'std', 'numel', 'median', 'gname', or a callable applied to
    each group's (non-NaN) values. `stat` may also be a list/tuple of any
    of the above, returning one array (or list, for 'gname') per stat, in
    order.

    'numel' counts only non-NaN values per group (this project's other
    numel-like helpers, e.g. `nnum`-equivalents, all mean valid count, and
    grp_means/grp_sem are reported alongside it as the same N).
    """
    if isinstance(stat, (list, tuple)):
        return tuple(grpstats(y, grp, s) for s in stat)

    grp = np.atleast_1d(np.asarray(grp, dtype=float))
    idx, uniq = grp2idx(grp)

    if stat == "gname":
        return grpname(uniq)

    y = np.atleast_1d(np.asarray(y, dtype=float))
    out = np.full(uniq.shape, np.nan)
    for i, v in enumerate(uniq):
        vals = y[idx == (i + 1.0)]
        vals = vals[~np.isnan(vals)]
        if stat == "mean":
            out[i] = np.mean(vals) if vals.size else np.nan
        elif stat == "median":
            out[i] = np.median(vals) if vals.size else np.nan
        elif stat == "std":
            out[i] = np.std(vals, ddof=1) if vals.size > 1 else (0.0 if vals.size == 1 else np.nan)
        elif stat == "sem":
            out[i] = np.std(vals, ddof=1) / np.sqrt(vals.size) if vals.size > 1 else (0.0 if vals.size == 1 else np.nan)
        elif stat == "numel":
            out[i] = vals.size
        elif callable(stat):
            out[i] = stat(vals) if vals.size else np.nan
        else:
            raise ValueError(f"Unknown grpstats statistic: {stat!r}")
    return out


def is_sk_member(unitnames: list[str], sk_filter: str | list[str]) -> np.ndarray:
    """Port of libpopulation/is_sk_member.m: test whether each string
    unitname matches a regex filter. sk_filter may be a single pattern
    (searched against every name) or a list of patterns (a name matches
    if any pattern matches it)."""
    if isinstance(sk_filter, str):
        return np.array([bool(re.search(sk_filter, name)) for name in unitnames], dtype=bool)
    return np.array([any(re.search(pat, name) for pat in sk_filter) for name in unitnames], dtype=bool)


def _is_numeric_array_like(x) -> bool:
    if isinstance(x, np.ndarray):
        return np.issubdtype(x.dtype, np.number)
    return len(x) > 0 and all(isinstance(v, (int, float, np.integer, np.floating)) for v in np.ravel(x))


def is_uk_member(unitkeys, unit_filter, str2key_func=None) -> np.ndarray:
    """Port of libpopulation/is_uk_member.m: test whether each row of
    `unitkeys` (unitkey5 format, [mid, sid, rid, eid, uid], or a list of
    dataname strings) matches any row of `unit_filter` ([n_filter, 3] or
    [n_filter, 5], NaN = wildcard for that column; or a list of dataname
    strings). `str2key_func` defaults to
    libtimeseries.population.str2unitkey5, matching MATLAB's `@str2unitkey5`
    default.

    A string/cell `unit_filter` gets one extra step real MATLAB applies:
    rows that parse as a "behavior" key (eid == -1 and uid == -1) have
    their eid/uid columns nulled to NaN (wildcard), so a behavior-only
    filter also matches neuron rows from the same session.
    """
    if str2key_func is None:
        from libtimeseries.population import str2unitkey5 as str2key_func

    if unit_filter is None or len(unit_filter) == 0:
        warnings.warn("Empty unit filter: select all")
        n_row = unitkeys.shape[0] if isinstance(unitkeys, np.ndarray) else len(unitkeys)
        return np.ones(n_row, dtype=bool)

    if not _is_numeric_array_like(unitkeys):
        unitkeys = str2key_func(unitkeys)
    unitkeys = np.asarray(unitkeys, dtype=float)

    if _is_numeric_array_like(unit_filter):
        unit_filter = np.asarray(unit_filter, dtype=float)
    else:
        unit_filter = str2key_func(unit_filter)
        b_beh = (unit_filter[:, 3] == -1) & (unit_filter[:, 4] == -1)
        unit_filter[b_beh, 3:5] = np.nan

    n_col = unit_filter.shape[1]
    if n_col == 3:
        uk = unitkeys[:, :3]
    elif n_col == 5:
        uk = unitkeys
    else:
        raise ValueError("filter should be either 3 or 5")

    diff = uk[:, None, :] - unit_filter[None, :, :]
    match = (diff == 0) | np.isnan(unit_filter)[None, :, :]
    return match.all(axis=2).any(axis=1)
