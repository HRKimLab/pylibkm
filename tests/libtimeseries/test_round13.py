"""Round 13: the remaining plot_mpsths.m options and plotsqscatter test_type='par',
checked against real MATLAB (ref_round13.mat, made by running plot_mpsths.m on
GCaMP_TrialOn.mat; script in validation/demo/matlab_scripts/make_ref_round13.m)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.io

from libtimeseries.psth_io import dict_to_psth, load_psth
from libtimeseries.psth_ops import filter_psth_group
from libtimeseries.population import get_mpsths_events, plot_mpsths

GCAMP = Path(r"Z:\km_lab\libkm\libtimeseries\GCaMP_TrialOn.mat")
REF = Path(__file__).parents[1] / "fixtures" / "ref_round13.mat"
requires_gcamp = pytest.mark.skipif(not GCAMP.exists(), reason="GCaMP_TrialOn.mat not reachable")


@pytest.fixture(scope="module")
def ref():
    return scipy.io.loadmat(REF, squeeze_me=True)


@pytest.fixture(scope="module")
def cpsth():
    return {n: dict_to_psth(d) for n, d in load_psth(str(GCAMP)).items()}


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def _plot(c, **kw):
    _, ax = plt.subplots()
    kw.setdefault("test_diff", False)
    return plot_mpsths(c, ax=ax, **kw), ax


@requires_gcamp
def test_grp_order_only_and_ginfo_legend(ref, cpsth):
    (avg, _), ax = _plot(cpsth, grp_order_only=True)
    np.testing.assert_allclose(avg.mean, ref["order_mean"], rtol=1e-10, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(avg.gname, ref["order_gname"])
    assert [t.get_text() for t in ax.get_legend().get_texts()] == list(ref["legend"])


@requires_gcamp
def test_pct_basediff(ref, cpsth):
    _, ax = _plot(cpsth, pct_basediff=True)
    ax2 = [a for a in ax.figure.axes if a is not ax][0]
    ln = ax2.lines[-1]
    np.testing.assert_allclose(ln.get_xdata(), ref["pct_x"], atol=1e-12)
    np.testing.assert_allclose(ln.get_ydata(), ref["pct_y"], atol=1e-12)


@requires_gcamp
def test_avg_grp(ref, cpsth):
    c1 = filter_psth_group(cpsth, np.array([True, False, False]))
    (avg, _), _ax = _plot(c1, avg_grp=ref["avg_grp"], psth_sort_format="no_sort")
    np.testing.assert_allclose(avg.gname, ref["avggrp_gname"])
    np.testing.assert_allclose(avg.mean, ref["avggrp_mean"], rtol=1e-10, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(avg.sem, ref["avggrp_sem"], rtol=1e-10, atol=1e-12, equal_nan=True)


@requires_gcamp
def test_use_subgrp_psths(ref, cpsth):
    names = list(ref["psth_names"])
    c2 = dict(cpsth)
    for n in names[5:8]:
        c2[n] = filter_psth_group({n: cpsth[n]}, np.array([True, False, True]))[n]
    (avg, _), _ax = _plot(c2, use_subgrp_psths=True, check_ginfo=False)
    np.testing.assert_allclose(avg.gname, ref["subgrp_gname"])
    np.testing.assert_allclose(avg.mean, ref["subgrp_mean"], rtol=1e-10, atol=1e-12, equal_nan=True)
    (avg0, _), _ax = _plot(c2, use_subgrp_psths=False, check_ginfo=False)
    np.testing.assert_allclose(avg0.mean, ref["nosubgrp_mean"], rtol=1e-10, atol=1e-12, equal_nan=True)


@requires_gcamp
@pytest.mark.parametrize("sort_by_grp,key", [(False, "img_unsorted"), (True, "img_sorted")])
def test_sort_by_grp_image(ref, cpsth, sort_by_grp, key):
    _, ax = _plot(cpsth, plot_type="image", sort_by_grp=sort_by_grp)
    img = np.asarray(ax.images[-1].get_array(), dtype=float)
    np.testing.assert_allclose(img, ref[key], rtol=1e-10, atol=1e-12, equal_nan=True)


def test_check_event_timing_modes():
    from libtimeseries.avggrp import Psth  # noqa: F401  (structure only)

    class P:
        def __init__(self, t):
            self.event = {"E": np.array([t])}

    c = {"a": P(0.0), "b": P(1.0)}
    with pytest.raises(ValueError):
        get_mpsths_events(c, event_header=["E"], check_event_timing=3)
    with pytest.warns(UserWarning):
        get_mpsths_events(c, event_header=["E"], check_event_timing=1)
    get_mpsths_events(c, event_header=["E"], check_event_timing=0)


def test_plotsqscatter_par_is_paired_ttest(ref):
    from libpopulation.stats import ttest_paired

    x, y = ref["sq_x"], ref["sq_y"]
    np.testing.assert_allclose(ttest_paired(x, y), ref["sq_p_par"], rtol=1e-10)
