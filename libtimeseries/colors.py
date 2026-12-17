from pathlib import Path

import numpy as np

_PARULA_LUT_PATH = Path(__file__).parent / "parula_colormap.csv"
_parula_cmap = None  # lazy-built matplotlib ListedColormap, cached


def get_parula_cmap():
    """MATLAB's default colormap (since R2014b), used by imagesc/image() and
    thus by image_continuous_array.m's raster. Not one of matplotlib's
    built-ins, so the exact 256-color LUT is pulled directly from MATLAB
    (`parula(256)`) and cached in parula_colormap.csv -- see that file's
    generation note in CLAUDE.md if it ever needs regenerating."""
    global _parula_cmap
    if _parula_cmap is None:
        from matplotlib.colors import ListedColormap

        lut = np.loadtxt(_PARULA_LUT_PATH, delimiter=",")
        _parula_cmap = ListedColormap(lut, name="parula")
        # MATLAB imagesc draws NaN with the lowest color of the colormap;
        # matplotlib's default is transparent (white)
        _parula_cmap.set_bad(lut[0])
    return _parula_cmap


_FIXED_CMAPS = {
    1: [[0, 0, 0]],
    2: [[0.7, 0.1, 0], [0, 0.1, 0.7]],
    3: [[1, 0, 0], [0, 0.7, 0.2], [0, 0, 0.7]],
    4: [[1, 0, 0], [0, 1, 0.4], [0, 0, 0.6], [0.8, 0, 1]],
    5: [[0.5, 0, 0], [1, 0.4, 0], [0.2, 0.6, 0.2], [0, 0.4, 1], [0.8, 0, 1]],
}


def get_cmap(n_color: int) -> np.ndarray:
    """Default colormap for group coloring. Port of libutil/get_cmap.m's
    bottom fallback switch (fixed palette for n_color<=5, evenly-spaced
    hues otherwise as a stand-in for the MATLAB `linspecer` dependency).
    Does NOT replicate get_cmap.m's own `global gP; gP.cmap` override
    check at the top of that function -- see `resolve_cmap` below for
    that half."""
    if n_color in _FIXED_CMAPS:
        return np.array(_FIXED_CMAPS[n_color], dtype=float)
    hues = np.linspace(0, 1, n_color, endpoint=False)
    from matplotlib.colors import hsv_to_rgb

    return hsv_to_rgb(np.stack([hues, np.full(n_color, 0.65), np.full(n_color, 0.85)], axis=1))


def resolve_cmap(n_color: int, override=None) -> np.ndarray:
    """Port of get_cmap.m's `global gP; if isfield(gP, 'cmap') ...` override
    check -- real MATLAB scripts routinely set a script-global `gP.cmap`
    (e.g. `gP.cmap = gP.cs.autumn;`, a cell array indexed by n_color) right
    before a population-plotting call, and every downstream `get_cmap(n)`
    call picks it up implicitly through that global. This project doesn't
    replicate MATLAB's ambient-workspace globals (see CLAUDE.md's "Known
    deviations" for the same reasoning applied elsewhere) -- `override` is
    the explicit-parameter equivalent, threaded through `plot_mpsths`/
    `plot_mpsths_table`'s own `cmap` kwarg instead of a global variable.

    `override` may be:
    - `None` -- no override, same as `get_cmap(n_color)`.
    - a `dict[int, array-like]` -- MATLAB's cell-array-indexed-by-n_color
      case (`gP.cmap{nColor}`). Falls back to `jet(n_color)` if `n_color`
      isn't a key (or maps to an empty entry), matching MATLAB's own
      fallback in that branch exactly (not `get_cmap`'s bottom switch).
    - a 2D array-like with `n_color` rows -- MATLAB's fixed-`double` case
      (`gP.cmap` itself is an `[n_color, 3]` matrix). Falls through to
      `get_cmap(n_color)` if the row count doesn't match `n_color`, same
      as MATLAB (the `double` case only returns early on an exact match).
    - a callable `f(n_color) -> [n_color, 3+]` -- MATLAB's function-handle
      case (`gP.cmap = @hsv`/`@autumn`). `n_color == 1` special-cases to
      black, matching MATLAB's own `if nColor == 1, cmap = [0 0 0]`.

    Any resulting RGB values >1 are treated as 0-255 scale and divided
    down, matching MATLAB's own `if any(any(cmap > 1)), cmap = cmap/255`.
    """
    if override is None:
        return get_cmap(n_color)

    if isinstance(override, dict):
        entry = override.get(n_color)
        if entry is None or len(entry) == 0:
            import matplotlib.pyplot as plt

            cmap = plt.cm.jet(np.linspace(0, 1, n_color))[:, :3]
        else:
            cmap = np.asarray(entry, dtype=float)
        if np.any(cmap > 1):
            cmap = cmap / 255.0
        return cmap

    if callable(override):
        if n_color == 1:
            return np.array([[0.0, 0.0, 0.0]])
        cmap = np.asarray(override(n_color), dtype=float)[:, :3]
        if np.any(cmap > 1):
            cmap = cmap / 255.0
        return cmap

    cmap = np.asarray(override, dtype=float)
    if cmap.shape[0] == n_color:
        if np.any(cmap > 1):
            cmap = cmap / 255.0
        return cmap
    return get_cmap(n_color)
