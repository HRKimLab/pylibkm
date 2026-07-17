import numpy as np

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
