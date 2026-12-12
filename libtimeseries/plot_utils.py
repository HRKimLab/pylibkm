"""Ports of small libtimeseries plotting helpers: plot_linesep.m, color_legend.m."""
import numpy as np


def plot_linesep(x, y, y_sep, *args, ax=None, **kwargs):
    """Port of plot_linesep.m: draw each column of y offset by y_sep.

    y : [len(x), nT]. Column j (0-based) is drawn at y[:, j] + (j+1)*y_sep,
    and ylim is set to [-y_sep, y_sep*(nT+1)], as in MATLAB. Extra args go
    to ax.plot. Returns the list of lines.
    """
    import matplotlib.pyplot as plt

    ax = ax or plt.gca()
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float)
    if y.ndim == 1:
        y = y[:, None]
    if x.size != y.shape[0]:
        raise ValueError("length(x) must equal size(y, 1)")
    n_t = y.shape[1]
    h = ax.plot(x, y + np.arange(1, n_t + 1)[None, :] * y_sep, *args, **kwargs)
    ax.set_ylim(-y_sep, y_sep * (n_t + 1))
    return h


def color_legend(legend):
    """Port of color_legend.m: colour each legend label like its line.

    Entries whose handle has no single colour (e.g. a bar container; MATLAB
    skips 'hggroup' entries) are left unchanged.
    """
    handles = getattr(legend, "legend_handles", None) or getattr(legend, "legendHandles", [])
    for text, h in zip(legend.get_texts(), handles):
        if not text.get_text() or not hasattr(h, "get_color"):
            continue
        c = h.get_color()
        if isinstance(c, str) or np.ndim(c) == 1:
            text.set_color(c)
