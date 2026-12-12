"""MATLAB-parity tests for round 7: test_psth (+ rocN), fit_psth (+ compute_gof),
plot_psth_xcorr's correlation matrix.

`ref_round7.mat` (synthetic, Z:\\km_lab\\libkm read-only):
    rng(31); x = -1:0.01:2; 40 trials, g = [1;2;...]; r = randn + 0.3*g in
    0.2 <= x < 0.6; r(3,50) = NaN; p = compute_avggrp(x, r, g);
    [pv,pt] = test_psth(p, [-0.5 0 0 1], 'peak_time');
    roc1/roc2 = rocN(response, baseline) for all trials / g==2 (the ROC
        value test_psth 'roc' returns; its p is a random permutation test)
    dp = test_psth(compute_avggrp(x, r, ones), [-0.5 0 0 1], 'dprime');
    X = six psths with mean sin(k x) + 0.1 k x.^2; yp = 0.3 + 2 X1 - 0.5 X2 + 1.2 X4 + noise
    [bF, gF] = fit_psth(yp, X, 'method', {'lsqlin_positive','regress'}, 'borders', [0 1]);
    [rF, pF] = corr(cc, 'rows', 'pairwise') on the six means with cc(5,2) = NaN.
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

from libtimeseries import psth_stats  # noqa: E402  (module import: pytest would collect a bare test_psth)
from libtimeseries.avggrp import compute_avggrp  # noqa: E402
from libtimeseries.fit_psth import compute_gof, fit_psth  # noqa: E402
from libtimeseries.population import corr_pairwise, plot_psth_xcorr  # noqa: E402

FIX = Path(__file__).parent.parent / "fixtures" / "ref_round7.mat"


@pytest.fixture(scope="module")
def m():
    return loadmat(FIX, squeeze_me=True, struct_as_record=False)


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def _avg(m, grp):
    with contextlib.redirect_stdout(io.StringIO()):
        return compute_avggrp(m["x"], m["r"], grp)


def test_test_psth_peak_time_matches_matlab(m):
    v, p = psth_stats.test_psth(_avg(m, m["g"].astype(float)), [-0.5, 0, 0, 1], "peak_time")
    np.testing.assert_allclose(v, m["pv"], rtol=1e-12)
    np.testing.assert_allclose(p, m["pt"], rtol=1e-12)


def test_test_psth_roc_value_matches_matlab(m):
    p = _avg(m, m["g"].astype(float))
    roc, pval = psth_stats.test_psth(p, [-0.5, 0, 0, 1], "roc", rng=0)
    assert roc == pytest.approx(m["roc1"], rel=1e-12)
    assert 0 <= pval <= 1
    roc2, _ = psth_stats.test_psth(p, [-0.5, 0, 0, 1], "roc", grp=2, rng=0)
    assert roc2 == pytest.approx(m["roc2"], rel=1e-12)


def test_test_psth_dprime_matches_matlab(m):
    d, _ = psth_stats.test_psth(_avg(m, np.ones(m["r"].shape[0])), [-0.5, 0, 0, 1], "dprime")
    assert d == pytest.approx(m["dp"], rel=1e-10)


def test_roc_signif_test_detects_shift():
    roc, p, lo, hi = psth_stats.roc_signif_test(np.arange(10) + 5.0, np.arange(10.0), rng=1)
    assert roc > 0.8 and p < 0.05 and lo <= hi


def _xpsths(m):
    x = m["x"]
    return {f"m1s{k}r1": SimpleNamespace(x=x, mean=np.sin(x * k) + 0.1 * k * x ** 2) for k in range(1, 7)}


def test_fit_psth_matches_matlab(m):
    yp = SimpleNamespace(x=m["yp"].x, mean=m["yp"].mean)
    b, gof = fit_psth(yp, _xpsths(m), method=["lsqlin_positive", "regress"], borders=[0, 1], rng=0)
    np.testing.assert_allclose(b, m["bF"], atol=1e-6)
    np.testing.assert_allclose([g["ss_ratio2"] for g in gof], m["gof_r2"], rtol=1e-6)
    np.testing.assert_allclose([g["sse"] for g in gof], m["gof_sse"], rtol=1e-5)
    np.testing.assert_allclose([g["ssr"] for g in gof], m["gof_ssr"], rtol=1e-5)
    with pytest.raises(NotImplementedError):
        fit_psth(yp, _xpsths(m), method=["lasso"], plot=False)


def test_compute_gof_single():
    g = compute_gof([1.0, 2, 3, np.nan], [1.0, 2, 4, 5])
    assert g["n"] == 4 and g["n_valid"] == 3
    assert g["sse"] == pytest.approx(1.0)


def test_corr_pairwise_matches_matlab(m):
    r, p = corr_pairwise(m["cc"])
    np.testing.assert_allclose(r, m["rF"], rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(p, m["pF"], rtol=1e-6, atol=1e-12)


def test_plot_psth_xcorr_smoke(m):
    x = m["x"]
    ps = {}
    for k, mid in enumerate([1, 1, 2, 2], start=1):
        with contextlib.redirect_stdout(io.StringIO()):
            ps[f"m{mid}s{k}r1"] = compute_avggrp(x, np.sin(x * k)[None, :] + np.random.default_rng(k).normal(size=(5, x.size)), np.ones(5))
    rf, pf, f1, f2 = plot_psth_xcorr(ps, grp=[1, 1, 2, 2])
    assert rf.shape == (4, 4)
    np.testing.assert_allclose(np.diag(rf), 1)
