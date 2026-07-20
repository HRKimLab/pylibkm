# Small numeric-grouping primitives used across libpopulation's plotting
# functions, replacing MATLAB Statistics Toolbox's grp2idx/grpstats (no
# direct scipy/numpy equivalent) -- see CLAUDE.md. Also cols2grp.m (a
# libutil.m function, not libpopulation, but a hard dependency of
# plot_bargrp/plot_barpair and used directly by demo_population_analysis_functions.m).
from __future__ import annotations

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
