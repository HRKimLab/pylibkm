"""Round 9: grp2cols, mgrp2idx, normalize_by_grp, get_session_filter, plot_mxmygrp.

`ref_round9.mat` (Z:\\km_lab\\libkm read-only): rng(9); x = randn(30,1), x(4) = NaN;
g = repmat([3;1;2],10,1), g(7) = NaN; d = grp2cols(x, g);
nz/ns = per-group zscore / x - nanmean(x) over grp2coloridx groups (normalize_by_grp's
intended loop -- the real file errors in current MATLAB);
[mi, ug, cL] = mgrp2idx([1 2; 0 5; 1 2; 0.5 1; 0 5]).
get_session_filter({'m3s2r1','m5s4r1','m6s3r1'}, {'m3s6r1','m5s2r1'}) printed
m3: 2:6, m5: 4, m6: 3.
"""
import contextlib
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from scipy.io import loadmat  # noqa: E402

from libpopulation.grouping import get_session_filter, grp2cols, mgrp2idx, normalize_by_grp  # noqa: E402
from libpopulation.xy_plots import plot_mxmygrp  # noqa: E402

FIX = Path(__file__).parent.parent / "fixtures" / "ref_round9.mat"


@pytest.fixture(scope="module")
def m():
    return loadmat(FIX, squeeze_me=True)


def test_grp2cols_matches_matlab(m):
    with contextlib.redirect_stdout(io.StringIO()):
        d = grp2cols(m["x"], m["g"])
    np.testing.assert_array_equal(d, m["d"])


def test_normalize_by_grp_matches_matlab(m):
    np.testing.assert_allclose(normalize_by_grp(m["x"], m["g"]), m["nz"], rtol=1e-12)
    np.testing.assert_allclose(normalize_by_grp(m["x"], m["g"], "subtract_mean"), m["ns"], rtol=1e-12)


def test_mgrp2idx_matches_matlab(m):
    idx, ug, labels = mgrp2idx(m["G"])
    np.testing.assert_array_equal(idx, m["mi"])
    np.testing.assert_array_equal(ug, m["ug"])
    assert labels == list(m["cL"])


def test_get_session_filter():
    with contextlib.redirect_stdout(io.StringIO()):
        s = get_session_filter(["m3s2r1", "m5s4r1", "m6s3r1"], ["m3s6r1", "m5s2r1", "m7s1r1"])
    assert s == {3: [2, 3, 4, 5, 6], 5: 4, 6: 3, 7: 1}


def test_plot_mxmygrp_smoke():
    fig, ax = plt.subplots()
    x = np.tile(np.arange(4.0), (4, 1))
    h, ug = plot_mxmygrp(x, x * 2, np.array([1.0, 2, np.nan, 1]), ax=ax)
    np.testing.assert_array_equal(ug.ravel(), [1, 2])
    assert len(ax.lines) == 3
    plt.close(fig)
