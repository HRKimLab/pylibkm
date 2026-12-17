# Port of libkm/libutil/setfig.m + gna.m: MATLAB's "declare a panel
# layout once with setfig, then repeatedly call gna to get the next
# axis" idiom -- pervasive across every protocol_specific/ script this
# project ports (AL_plot_single_session_emag.m/beh.m, etc.). This
# project's usual explicit `plt.subplots()`-then-index style is a poor
# match for literal 1:1 diffability against those MATLAB sources, so this
# pair keeps MATLAB's own implicit "current figure, next axis" global
# state instead, riding on matplotlib.pyplot's own current-figure state
# (set by plt.figure()) rather than inventing a separate one.
#
# Not ported (no headless/meaningful Python equivalent, or unused by any
# script this project has ported so far -- see get_panel_layout.m/
# create_figure.m/gna.m for the real versions):
#   - create_figure.m's MATLAB-desktop screen-size detection, figure
#     positioning to keep the title bar on screen, and PaperSize/
#     PaperPosition print setup.
#   - the paper/window sizing create_figure.m does per orient_f (the panel
#     grid get_panel_layout.m picks per orient_f IS ported); figure size is
#     set by the figsize_scale knob instead.
#   - gna.m's axis_id argument (re-fetch/rebuild specific existing axes)
#     and bNewFig mode (one whole figure per panel instead of a subplot
#     grid) -- neither is used anywhere in the MATLAB scripts this
#     project has ported so far.
from __future__ import annotations

import matplotlib.pyplot as plt

_state = {"h": 1, "v": 1, "i": 1}


def _ceil_div(a, b):
    return -(-a // b)


def _panel_layout(n_panel: int, orient: int = 0) -> tuple[int, int]:
    """Port of get_panel_layout.m: (n_row, n_col) for n_panel panels.
    orient 0/2 = landscape, 1 = portrait, 3 = at most 3 rows."""
    if orient in (0, 2):
        table = [(3, None), (4, (2, 2)), (6, (2, 3)), (8, (2, 4)), (12, (3, 4)), (15, (3, 5)),
                 (20, (4, 5)), (24, (4, 6)), (28, (4, 7)), (32, (4, 8))]
        tail = (4, _ceil_div(n_panel, 4))
    elif orient == 1:
        table = [(3, None), (6, (3, 2)), (8, (4, 2)), (12, (4, 3)), (15, (5, 3)),
                 (20, (5, 4)), (24, (6, 4)), (28, (7, 4)), (32, (8, 4))]
        tail = (_ceil_div(n_panel, 4), 4)
    elif orient == 3:
        table = [(3, None), (4, (2, 2)), (6, (2, 3)), (8, (2, 4)), (12, (3, 4)), (15, (3, 5))]
        tail = (3, _ceil_div(n_panel, 3))
    else:
        # MATLAB's switch has no otherwise and then fails on an undefined n_row
        raise ValueError(f"orient must be 0, 1, 2 or 3, not {orient!r}")
    for limit, layout in table:
        if n_panel <= limit:
            return (n_panel, 1) if layout is None else layout
    return tail


def setfig(h: int, v: int | None = None, title: str = "", orient_f=None, *, figsize_scale: float = 1.0):
    """Port of setfig.m: start a new figure laid out as an h (rows) x v
    (cols) grid of panels -- call gna() repeatedly afterward to get each
    one in turn, matching MATLAB's `subplot(h, v, i)` numbering (fills
    left-to-right across the top row, then the next row).

    h : row count, if v is given; or a panel COUNT if v is omitted, in
        which case the actual (row, col) grid is auto-computed (see
        _panel_layout), matching MATLAB's one-argument `setfig(h)` form.
    v : column count; omit to auto-compute the grid from h as a count.
    title : figure suptitle (MATLAB's sTitle) -- for accumulating a title
        onto one axes instead, see libpopulation.plotting._atitle.
    orient_f : get_panel_layout.m's orient (0/2 landscape, 1 portrait,
        3 at most 3 rows); picks the grid when v is omitted. None means
        MATLAB's gP.orient-unset default, 0. Only the grid is ported, not
        create_figure.m's paper/window sizing.
    figsize_scale : plain multiplier on a fixed base per-panel size (no
        physical paper-size/screen-size logic, unlike real create_figure.m).

    Returns the created Figure.
    """
    if v is None:
        h, v = _panel_layout(h, 0 if orient_f is None else orient_f)
    fig = plt.figure(figsize=(4.0 * v * figsize_scale, 3.2 * h * figsize_scale))
    if title:
        fig.suptitle(title)
    _state["h"], _state["v"], _state["i"] = h, v, 1
    return fig


def gna():
    """Port of gna.m: return the next axis in the grid setfig() declared
    on the current figure, advancing the panel counter. Raises
    IndexError (matching gna.m's own "too many axes" error) rather than
    silently wrapping or growing the grid."""
    h, v, i = _state["h"], _state["v"], _state["i"]
    if i > h * v:
        raise IndexError(f"too many axes ({i}). increase h({h}), v({v})")
    ax = plt.subplot(h, v, i)
    _state["i"] = i + 1
    return ax
