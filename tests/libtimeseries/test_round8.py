"""Round 8: psths2rocarray, load_psth_files, resample_psths,
plot_mpsth_xneuron_trials, draw_errorbar 'patch_tp'.

`ref_round8.mat` (Z:\\km_lab\\libkm read-only): rng(8); three roc_val arrays
(3x12, 3x10 with (2,1)=NaN, 3x11) -> comb = psths2rocarray(s, fieldnames(s));
nlk = # psths from load_psth_files('lick_ab_RewOn.mat', [159 209 210],
'analysis_root', 'Z:\\km_lab\\libkm\\demo\\result\\').
"""
import contextlib
import io
from pathlib import Path
from types import SimpleNamespace

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from scipy.io import loadmat  # noqa: E402

from libpopulation.xy_plots import draw_errorbar  # noqa: E402
from libtimeseries.avggrp import compute_avggrp  # noqa: E402
from libtimeseries.population import plot_mpsth_xneuron_trials, resample_psths  # noqa: E402
from libtimeseries.psth2rate import psths2rocarray  # noqa: E402
from libtimeseries.psth_io import load_psth_files  # noqa: E402

FIX = Path(__file__).parent.parent / "fixtures" / "ref_round8.mat"
DEMO = Path(r"Z:\km_lab\libkm\demo\result")


@pytest.fixture(scope="module")
def m():
    return loadmat(FIX, squeeze_me=True)


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def test_psths2rocarray_matches_matlab(m):
    ps = {"m1s1r1": {"roc_val": m["r1"]}, "m1s2r1": SimpleNamespace(roc_val=m["r2"]), "m2s1r1": {"roc_val": m["r3"]}}
    np.testing.assert_allclose(psths2rocarray(ps, plot=True), m["comb"], rtol=1e-14)


@pytest.mark.skipif(not DEMO.exists(), reason="demo data not reachable")
def test_load_psth_files_count_matches_matlab(m):
    with pytest.warns(UserWarning), contextlib.redirect_stdout(io.StringIO()):
        comb, _, miss, _ = load_psth_files("lick_ab_RewOn.mat", [159, 209, 210], DEMO)
    assert len(comb) == m["nlk"]
    with contextlib.redirect_stdout(io.StringIO()):
        _, _, miss, _ = load_psth_files("lick_ab_RewOn.mat", [159], DEMO, ["m159s99r1"])
    assert miss == ["m159s99r1"]


def _psth(x, rsp, grp):
    with contextlib.redirect_stdout(io.StringIO()):
        p = compute_avggrp(x, rsp, grp)
    p.rate_rsp = rsp
    return p


def test_resample_psths_one_trial_per_group_is_deterministic():
    x = np.arange(0, 1, 0.1)
    a = np.vstack([np.full(10, 1.0), np.full(10, 2.0)])
    b = np.vstack([np.full(10, 10.0), np.full(10, 20.0)])
    ps = {"m1s1r1": _psth(x, a, np.array([1.0, 2.0])), "m1s2r1": _psth(x, b, np.array([1.0, 2.0]))}
    _, pop, miss = resample_psths(ps, [1, 1], estimator="sum", rng=0)
    np.testing.assert_allclose(pop.rate_rsp, [[11.0] * 10, [22.0] * 10])
    assert miss == []
    _, popz, _ = resample_psths(ps, [1, 1], rng=0, plot=False)
    t = np.array([[11.0] * 10, [22.0] * 10])
    np.testing.assert_allclose(popz.rate_rsp, (t - t.mean()) / t.std(ddof=1))


def test_plot_mpsth_xneuron_trials_smoke():
    x = np.arange(0, 1, 0.1)
    rng = np.random.default_rng(0)
    ps = {f"m1s{k}r1": _psth(x, rng.normal(size=(6, 10)), np.repeat([1.0, 2.0], 3)) for k in (2, 1)}
    fig, axes, out = plot_mpsth_xneuron_trials(ps)
    assert list(out) == ["m1s1r1", "m1s2r1"] and len(axes) == 2
    with pytest.raises(ValueError):  # 'both' is ported now (test_round11.py)
        plot_mpsth_xneuron_trials(ps, plot_type="x")


def test_draw_errorbar_patch_tp():
    fig, ax = plt.subplots()
    ln = draw_errorbar([1, 2, 3], [4, 5, 4], [1.2, 1.5, 1], [1, 0, 0], "patch_tp", ax=ax)
    assert ln is ax.lines[-1] and len(ax.patches) == 1
    assert ax.patches[0].get_alpha() == pytest.approx(0.3)
