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
#   - setfig's orient_f beyond "landscape" (get_panel_layout.m's orient=0
#     case): orient=1 (portrait) and orient=2 (size figure by panel
#     count) exist in MATLAB only to pick a paper-friendly panel grid or
#     window size; a saved figure here has no fixed physical size to
#     match, so this port always uses the orient=0 grid formula and a
#     separate figsize_scale knob for panel size (the orient_f parameter
#     is still accepted, for call-site compatibility with a literally
#     ported `setfig(h, v, title, orient_f)`, but ignored).
#   - gna.m's axis_id argument (re-fetch/rebuild specific existing axes)
#     and bNewFig mode (one whole figure per panel instead of a subplot
#     grid) -- neither is used anywhere in the MATLAB scripts this
#     project has ported so far.
from __future__ import annotations

import matplotlib.pyplot as plt

_state = {"h": 1, "v": 1, "i": 1}


def _panel_layout(n_panel: int) -> tuple[int, int]:
    """Port of get_panel_layout.m's orient=0/2 case (landscape) -- the
    only orient this port's setfig() ever computes (see module
    docstring). Returns (n_row, n_col)."""
    if n_panel <= 3:
        return n_panel, 1
    if n_panel == 4:
        return 2, 2
    if n_panel <= 6:
        return 2, 3
    if n_panel <= 8:
        return 2, 4
    if n_panel <= 12:
        return 3, 4
    if n_panel <= 15:
        return 3, 5
    if n_panel <= 20:
        return 4, 5
    if n_panel <= 24:
        return 4, 6
    if n_panel <= 28:
        return 4, 7
    if n_panel <= 32:
        return 4, 8
    n_row = 4
    return n_row, -(-n_panel // n_row)  # ceil division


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
    orient_f : accepted for call-site compatibility with a literally
        ported `setfig(h, v, title, orient_f)` (real MATLAB's 4th arg);
        ignored (see module docstring).
    figsize_scale : plain multiplier on a fixed base per-panel size (no
        physical paper-size/screen-size logic, unlike real create_figure.m).

    Returns the created Figure.
    """
    if v is None:
        h, v = _panel_layout(h)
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
