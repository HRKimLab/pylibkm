"""Port of libkm/libutil/remap_array.m."""
import warnings

import numpy as np


def remap_array(s, x, y):
    """Replace each value x[i] in `s` with y[i].

    NaNs in `s` become the y paired with a NaN in `x` (only one NaN is
    allowed in x), or stay NaN. Warns, as MATLAB does, when some values
    of `s` are not in `x` (those values are kept).
    """
    s = np.asarray(s, dtype=float)
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if x.shape != y.shape:
        raise ValueError("x and y must have the same size")
    s2 = s.copy()
    done = np.zeros(s.shape, dtype=bool)
    for xi, yi in zip(x, y):
        b = s == xi
        s2[b] = yi
        done |= b
    nan_s = np.isnan(s)
    if nan_s.any():
        nan_x = np.isnan(x)
        if nan_x.any():
            if nan_x.sum() != 1:
                raise ValueError("only one NaN allowed in x")
            s2[nan_s] = y[nan_x][0]
        else:
            s2[nan_s] = np.nan
        done |= nan_s
    if not done.all():
        warnings.warn(f"remap_array: Not all elements were remapped: {np.unique(s[~done])}")
    return s2
