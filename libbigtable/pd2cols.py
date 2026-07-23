# Port of libkm/libbigtable/pd2cols.m. First real caller in this port:
# protocol_specific/DARamping/pop_DASensor_ramping.py.
from __future__ import annotations

import warnings

import numpy as np


def pd2cols(mid_col: np.ndarray, v: np.ndarray, b_v1: np.ndarray, b_v2: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Port of pd2cols.m: separate a single aPD column into two per-mouse
    columns using two row masks. Real MATLAB reads `aPD` via
    `evalin('base', 'aPD')` instead of taking it as an argument -- this
    port takes `mid_col` (aPD's own mid column, i.e. `apd[:, 0]`)
    explicitly instead, same treatment as every other `evalin('base',
    ...)` case elsewhere in this project.

    For each unique mid in `mid_col`: if exactly one row satisfies
    `mid_col==mid & b_v1`, that row's `v` value goes in column 0; same
    for `b_v2` -> column 1. Zero matches leaves NaN; more than one match
    warns (matching real MATLAB's `warning(...)`) and also leaves NaN --
    real MATLAB's `elseif nnz(bbV1) > 1` branch only warns, it never
    assigns.

    Returns (mids, cols) -- mids is the sorted unique mid list, cols is
    [n_mid, 2].
    """
    mid_col = np.asarray(mid_col, dtype=float)
    v = np.asarray(v, dtype=float)
    b_v1 = np.asarray(b_v1, dtype=bool)
    b_v2 = np.asarray(b_v2, dtype=bool)
    assert mid_col.shape[0] == v.shape[0], "mid_col and v should have the same # of rows"

    mids = np.unique(mid_col[~np.isnan(mid_col)])
    cols = np.full((mids.size, 2), np.nan)
    for i_m, mid in enumerate(mids):
        bb_v1 = (mid_col == mid) & b_v1
        bb_v2 = (mid_col == mid) & b_v2
        n1 = int(np.count_nonzero(bb_v1))
        if n1 == 1:
            cols[i_m, 0] = v[bb_v1][0]
        elif n1 > 1:
            warnings.warn(f"# of v matching the condition: {n1}")
        n2 = int(np.count_nonzero(bb_v2))
        if n2 == 1:
            cols[i_m, 1] = v[bb_v2][0]
        elif n2 > 1:
            warnings.warn(f"# of v matching the condition: {n2}")
    return mids, cols
