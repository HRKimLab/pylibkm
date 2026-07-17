from dataclasses import dataclass

import numpy as np

from .colors import get_cmap


@dataclass
class GroupInfo:
    cmap: np.ndarray
    n_color: int
    grp_idx: np.ndarray  # 1-based float, NaN for invalid trials
    gname: np.ndarray  # unique group values, ascending
    gnumel: np.ndarray  # count of valid trials per group


def grp2coloridx(grp, grp_lim: int = 10) -> GroupInfo:
    """Port of libpopulation/grp2coloridx.m.

    Finds the first column of `grp` with <= grp_lim unique non-NaN values and
    uses it for group coloring/indexing. Falls back to a single group
    (grp_idx = 1 for every trial) if no such column qualifies.
    """
    grp = np.asarray(grp, dtype=float)
    if grp.ndim == 1:
        grp = grp[:, None]
    n_trial = grp.shape[0]

    n_color = 1
    grp_idx = np.ones(n_trial, dtype=float)
    gname = np.array([1.0])
    gnumel = np.array([float(n_trial)])

    for i_col in range(grp.shape[1]):
        col = grp[:, i_col]
        valid = ~np.isnan(col)
        uv = np.unique(col[valid])
        if uv.size <= grp_lim:
            idx = np.searchsorted(uv, col) + 1  # 1-based
            idx = idx.astype(float)
            idx[~valid] = np.nan
            gname = uv
            gnumel = np.array([np.count_nonzero(col == v) for v in uv], dtype=float)
            n_color = uv.size
            grp_idx = idx
            break

    cmap = get_cmap(n_color)
    return GroupInfo(cmap=cmap, n_color=n_color, grp_idx=grp_idx, gname=gname, gnumel=gnumel)
