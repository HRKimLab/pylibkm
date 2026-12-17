"""plot_scatter / plotsqscatter markers, sizes, colours, axis limits and legend
vs the gscatter lines real MATLAB draws (ref_scatter_style.mat, made by
validation/demo/matlab_scripts/make_ref_scatter_style.m with gP empty), plus
get_cmap/linspecer vs MATLAB (ref_linspecer.mat)."""
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.io

from libpopulation.plotting import plot_scatter, plotsqscatter
from libtimeseries.colors import get_cmap, linspecer

FIX = Path(__file__).parents[1] / "fixtures"
CASES = scipy.io.loadmat(FIX / "ref_scatter_style.mat", squeeze_me=True, struct_as_record=False)["cases"]
MARK = {".": ".", "v": "v", "*": "*", "x": "x", "o": "o", "+": "+", "square": "s", "diamond": "D",
        "^": "^", "<": "<", ">": ">", "pentagram": "p", "hexagram": "h"}


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def test_linspecer_and_get_cmap_match_matlab():
    ref = scipy.io.loadmat(FIX / "ref_linspecer.mat")
    for n in range(1, 41):
        np.testing.assert_allclose(linspecer(n), ref[f"n{n}"], atol=1e-12)
        np.testing.assert_allclose(get_cmap(n), ref[f"g{n}"], atol=1e-12)


@pytest.mark.parametrize("case", CASES, ids=[c.name for c in CASES])
def test_scatter_style_matches_matlab(case):
    _, ax = plt.subplots()
    kw = {} if np.size(case.cmap) == 0 else {"cmap": np.atleast_2d(case.cmap)}
    fn = plotsqscatter if case.name.startswith("sq_") else plot_scatter
    res = fn(case.x, case.y, case.grp, ax=ax, **kw)
    handles = res.handles
    markers = np.atleast_1d(case.marker)
    assert len(handles) == markers.size
    for k, h in enumerate(handles):
        mk = MARK[str(markers[k])]
        assert h.get_marker() == mk
        ms = np.atleast_1d(case.msize)[k]
        assert h.get_markersize() == pytest.approx(ms * 2 / 3 if mk == "." else ms)
        np.testing.assert_allclose(matplotlib.colors.to_rgb(h.get_color()), np.atleast_2d(case.color)[k], atol=1e-12)
        if mk != ".":
            assert h.get_markerfacecolor() == "none"
        xd = np.atleast_1d(np.atleast_1d(case.xdata)[k] if markers.size > 1 else case.xdata).astype(float)
        np.testing.assert_array_equal(np.asarray(h.get_xdata(), dtype=float), xd)
    np.testing.assert_allclose(ax.get_xlim(), case.xlim, atol=1e-12)
    np.testing.assert_allclose(ax.get_ylim(), case.ylim, atol=1e-12)
    leg = ax.get_legend()
    want = [str(s) for s in np.atleast_1d(case.legend)] if np.size(case.legend) else []
    got = [t.get_text() for t in leg.get_texts()] if leg else []
    # p-values are left out: MATLAB's Spearman corr uses the AS 89 approximation
    # for N >= 10, which corr_n does not implement (see CLAUDE.md, libpopulation deviations)
    strip = lambda labels: [re.sub(r", p=[^)]*\)$", ")", t) for t in labels]  # noqa: E731
    assert strip(got) == strip(want)
