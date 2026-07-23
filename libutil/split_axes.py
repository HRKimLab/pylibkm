# Port of libkm/libutil/split_axes.m. Previously simplified away as
# "purely cosmetic" (see CLAUDE.md's earlier scope note); actually needed
# once pop_DASensor_ramping.py's panel layouts were checked directly
# against real MATLAB and found not to match -- MATLAB subdivides a
# single grid cell's footprint into 2+ stacked/side-by-side sub-panels,
# not separate full-size grid cells, and the difference is visually
# obvious once compared (caught by user review).
from __future__ import annotations

import numpy as np


def split_axes(ax, h: int = 1, v: int = 1, p_gap: float = 0.1):
    """Port of libutil/split_axes.m: subdivide an existing axes' bounding
    box into an h (horizontal, columns) x v (vertical, rows) grid of new
    axes carved out of that same footprint, with `p_gap` fraction of gap
    between adjacent cells.

    Returns a [v, h] object array of axes, row 0 = bottom (matching real
    MATLAB's `pV = linspace(y0, y0+height, v+1)` -- position(2) is
    measured from the bottom in MATLAB's Y-up convention, so ax[0, :] is
    the bottom row, not the top). `ax[0, 0]` reuses `ax` itself
    (repositioned), matching real MATLAB's `ax(1,1) = orig_ax`; every
    other cell is a freshly-created axes.
    """
    fig = ax.figure
    x0, y0, width, height = ax.get_position().bounds

    p_h = np.linspace(x0, x0 + width, h + 1)
    w_h = (p_h[1] - p_h[0]) * (1 - p_gap)
    p_v = np.linspace(y0, y0 + height, v + 1)
    w_v = (p_v[1] - p_v[0]) * (1 - p_gap)

    axes_grid = np.empty((v, h), dtype=object)
    for i_h in range(h):
        for i_v in range(v):
            rect = [p_h[i_h], p_v[i_v], w_h, w_v]
            if i_h == 0 and i_v == 0:
                ax.set_position(rect)
                axes_grid[0, 0] = ax
            else:
                axes_grid[i_v, i_h] = fig.add_axes(rect)
    return axes_grid
