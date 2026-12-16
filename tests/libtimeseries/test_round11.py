"""Round 11 (DARamping session scripts): psth2rate 'peaktime'/'peak',
partialcorr, plot_mpsths individual_events/tag_grp.

ref_round11.mat: MATLAB psth2rate on the real GCaMP_TrialOn.mat psths
(windows [0.5 3] and per-group [-1 1; 0 2; 1 4]) and partialcorr on rng(11)
data (z one column, then two)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pytest
import scipy.io as sio

from libpopulation.stats import partialcorr
from libtimeseries.psth2rate import psth2rate
from libtimeseries.psth_io import dict_to_psth, load_psth
from libtimeseries.population import plot_mpsths

FIX = Path(__file__).parents[1] / "fixtures" / "ref_round11.mat"
GCAMP = Path(r"Z:\km_lab\libkm\libtimeseries\GCaMP_TrialOn.mat")
REF = sio.loadmat(FIX)


def test_partialcorr_matches_matlab():
    x, y, z = REF["x"].ravel(), REF["y"].ravel(), REF["z"]
    for zz, r, p in [(z[:, 0], "r1", "p1"), (z, "r2", "p2")]:
        rho, pval = partialcorr(x, y, zz)
        np.testing.assert_allclose([rho, pval], [REF[r].item(), REF[p].item()], rtol=1e-10)


@pytest.fixture(scope="module")
def gcamp():
    if not GCAMP.exists():
        pytest.skip("GCaMP_TrialOn.mat not reachable")
    d = load_psth(GCAMP)
    return {str(f[0]): dict_to_psth(d[str(f[0])]) for f in REF["fns"].ravel()}


@pytest.mark.parametrize("key,win,func", [
    ("pk", [0.5, 3], "peaktime"),
    ("pv", [0.5, 3], "peak"),
    ("pk2", [[-1, 1], [0, 2], [1, 4]], "peaktime"),
])
def test_psth2rate_peak_matches_matlab(gcamp, key, win, func):
    got = np.array([psth2rate(p, 0, np.array(win, float), func) for p in gcamp.values()])
    np.testing.assert_allclose(got, REF[key], equal_nan=True)


def test_psth2rate_unported_keyword_raises(gcamp):
    with pytest.raises(NotImplementedError):
        psth2rate(next(iter(gcamp.values())), 0, np.array([0.5, 3]), "sum")


def test_plot_mpsths_individual_events_and_tag_grp(gcamp):
    import matplotlib.pyplot as plt

    with pytest.raises(ValueError):
        plot_mpsths(gcamp, individual_events=True, individual_psths=False, test_diff=False)
    fig, ax = plt.subplots()
    plot_mpsths(gcamp, ax=ax, tag_grp=True, test_diff=False)
    gids = {a.get_gid() for a in ax.get_children() if a.get_gid()}
    assert gids == {"G1", "G2", "G3"}
    plt.close(fig)


def test_plotsqscatter_setlim_range_and_all_nan():
    """setlim.m: 7% margin on the data range; [-1 1] when every value is NaN."""
    import warnings

    import matplotlib.pyplot as plt

    from libpopulation.plotting import plotsqscatter

    fig, ax = plt.subplots()
    plotsqscatter(np.array([0.0, 1.0]), np.array([0.5, 2.0]), ax=ax)
    # x: [0 1] +- 0.07, y: [0.5 2] +- 0.105 -> outer limits
    np.testing.assert_allclose(ax.get_xlim(), (-0.07, 2.105))
    fig2, ax2 = plt.subplots()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plotsqscatter(np.full(3, np.nan), np.full(3, np.nan), ax=ax2)
    np.testing.assert_allclose(ax2.get_xlim(), (-1, 1))
    plt.close("all")


def test_plot_scatter_grp_lim_collapses_groups_for_zscore():
    """plot_scatter.m: with grp_zscore, more than grp_lim groups -> one group."""
    import matplotlib.pyplot as plt

    from libpopulation.plotting import plot_scatter

    rng = np.random.default_rng(0)
    x, y = rng.normal(size=30), rng.normal(size=30)
    grp = np.repeat(np.arange(10), 3).astype(float)
    r_one = plot_scatter(x, y, grp, grp_zscore=2, grp_lim=5, ax=plt.subplots()[1])
    r_ref = plot_scatter(x - x.mean(), y - y.mean(), None, ax=plt.subplots()[1])
    np.testing.assert_allclose([r_one.r, r_one.p], [r_ref.r, r_ref.p])
    plt.close("all")


def test_compute_avggrp_scalar_x_base_without_sample_gives_nan():
    """compute_avggrp.m: a scalar x_base not in x gives an empty baseline, so
    pBaseDiff stays NaN (Python used to crash)."""
    from libtimeseries.avggrp import compute_avggrp

    rng = np.random.default_rng(1)
    x = np.arange(0, 1.0, 0.01) + 0.005
    rate = rng.normal(size=(20, x.size))
    grp = np.repeat([1.0, 2.0], 10)
    psth = compute_avggrp(x, rate, grp, test_diff=True, x_base=0.0)
    assert np.all(np.isnan(psth.pBaseDiff))


def test_plot_timecourse_use_this_psth_and_xneuron_both():
    """use_this_psth: plot a precomputed rate_rsp/grp; the psth equals
    compute_avggrp on the same trials. plot_mpsth_xneuron 'both' pages."""
    import matplotlib.pyplot as plt

    from libtimeseries.avggrp import compute_avggrp
    from libtimeseries.plot_timecourse import plot_timecourse
    from libtimeseries.population import plot_mpsth_xneuron_trials

    rng = np.random.default_rng(2)
    x = np.round(np.arange(-1, 2, 0.01), 2)
    cp = {}
    for i in range(5):
        rate = rng.normal(size=(30, x.size))
        grp = np.repeat([1.0, 2.0, 3.0], 10)
        p = compute_avggrp(x, rate, grp)
        p.rate_rsp, p.grp = rate, grp
        cp[f"m1s{i + 1}r1e0u1"] = p
    res = plot_timecourse("stream", None, None, None, None, use_this_psth=cp["m1s1r1e0u1"])
    ref = compute_avggrp(x, cp["m1s1r1e0u1"].rate_rsp, cp["m1s1r1e0u1"].grp, test_bin=10)
    np.testing.assert_allclose(res.psth.mean, ref.mean)
    fig, axes, psths = plot_mpsth_xneuron_trials(cp, plot_type="both", n_row=2, n_col=1, trial_lim=[1, 15])
    assert len(fig._pylibkm_pages) == 3 and len(axes) == 5
    # trial_lim keeps trials 1-15 only: group 3 (trials 21-30) is gone
    assert psths["m1s1r1e0u1"].mean.shape[0] == 2
    plt.close("all")
