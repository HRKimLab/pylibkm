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
    bottom fallback switch: fixed palette for n_color<=5, `linspecer(n)`
    otherwise. Does NOT replicate get_cmap.m's own `global gP; gP.cmap`
    override check at the top of that function -- see `resolve_cmap` below
    for that half."""
    if n_color in _FIXED_CMAPS:
        return np.array(_FIXED_CMAPS[n_color], dtype=float)
    return linspecer(n_color)


# km_export/linspecer.m (Jonathan Lansey), default (non-qualitative) branch only.
_SET1 = np.array([[55, 126, 184], [228, 26, 28], [77, 175, 74], [255, 127, 0], [152, 78, 163]], dtype=float)
_SET1[0] *= 0.85
_SET1 = (_SET1 / 255) * 0.8 + 0.2                     # brighten(..., .8)
_SET1JL = np.array([[228, 26, 28], [55, 126, 184], [77, 175, 74], [255, 127, 0], [255, 237, 111],
                    [166, 86, 40], [247, 129, 191], [153, 153, 153], [152, 78, 163]], dtype=float)
_SET1JL[4] *= 0.85
_SET1JL = (_SET1JL / 255) * 0.9 + 0.1                 # brighten(...) default frac .9


def _linspecer_colorm(n: int) -> np.ndarray:
    """linspecer.m's colorm(): colorbrewer 'Spectral' (11 colours, yellow
    dimmed by .95) pchip-interpolated to n colours, flipped."""
    from scipy.interpolate import PchipInterpolator

    if n == 1:
        return np.array([[0.2005, 0.5593, 0.7380]])
    if n == 2:
        return np.array([[0.2005, 0.5593, 0.7380], [0.9684, 0.4799, 0.2723]])
    f = 0.95
    cmapp = np.array([[158, 1, 66], [213, 62, 79], [244, 109, 67], [253, 174, 97], [254, 224, 139],
                      [255 * f, 255 * f, 191 * f], [230, 245, 152], [171, 221, 164], [102, 194, 165],
                      [50, 136, 189], [94, 79, 162]], dtype=float)
    x = np.linspace(1, n, cmapp.shape[0])
    xi = np.arange(1, n + 1, dtype=float)
    out = np.column_stack([PchipInterpolator(x, cmapp[:, i])(xi) for i in range(3)])
    return np.flipud(out / 255)


def linspecer(n: int) -> np.ndarray:
    """Port of km_export/linspecer.m (`linspecer(N)`, no options): [n, 3] RGB."""
    if n <= 0:
        return np.zeros((0, 3))
    if n == 1:
        return np.array([[55, 126, 184]]) / 255
    if n <= 5:
        return _SET1[:n].copy()
    if n <= 9:
        return _SET1JL[:n].copy()
    return _linspecer_colorm(n)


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
