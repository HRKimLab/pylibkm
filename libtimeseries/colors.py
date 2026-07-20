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
    return _parula_cmap


_FIXED_CMAPS = {
    1: [[0, 0, 0]],
    2: [[0.7, 0.1, 0], [0, 0.1, 0.7]],
    3: [[1, 0, 0], [0, 0.7, 0.2], [0, 0, 0.7]],
    4: [[1, 0, 0], [0, 1, 0.4], [0, 0, 0.6], [0.8, 0, 1]],
    5: [[0.5, 0, 0], [1, 0.4, 0], [0.2, 0.6, 0.2], [0, 0.4, 1], [0.8, 0, 1]],
}


def get_cmap(n_color: int) -> np.ndarray:
    """Default colormap for group coloring. Port of libutil/get_cmap.m
    (fixed palette for n_color<=5, evenly-spaced hues otherwise as a stand-in
    for the MATLAB `linspecer` dependency)."""
    if n_color in _FIXED_CMAPS:
        return np.array(_FIXED_CMAPS[n_color], dtype=float)
    hues = np.linspace(0, 1, n_color, endpoint=False)
    from matplotlib.colors import hsv_to_rgb

    return hsv_to_rgb(np.stack([hues, np.full(n_color, 0.65), np.full(n_color, 0.85)], axis=1))
