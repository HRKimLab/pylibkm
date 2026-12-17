"""Round 12 (pop_DARampingSU port): regress_perp, plotsqscatter_hist,
brighter.m's factor, is_sk_member's empty pattern, plot_scatter's cmap and
per-group marker shapes, resample_psths cmap, psth2rate trial_data,
filter_psth_group on psth.event, tabular whitespace.

ref_round12.mat: MATLAB regress_perp on rng(5) data, brighter([0 0 0; 1 0 0], 3)
and is_sk_member({'m1s1r1','m2s3r1','m3s1r1'}, {'', 'm2'})."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.io as sio

from libbigtable.tabular_dataset import load_tabular_dataset_info
from libpopulation.grouping import is_sk_member
from libpopulation.plotting import _brighter, plot_scatter, plotsqscatter_hist
from libpopulation.stats import regress_perp
from libtimeseries.avggrp import Psth
from libtimeseries.population import _brighter3, resample_psths
from libtimeseries.psth2rate import psth2rate
from libtimeseries.psth_ops import filter_psth_group

REF = sio.loadmat(Path(__file__).parents[1] / "fixtures" / "ref_round12.mat")


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def test_regress_perp_matches_matlab():
    x, y = REF["x"].ravel(), REF["y"].ravel()
    b, a, bint, aint, r, p = regress_perp(x, y, rng=0)
    # MATLAB fits by iterative lsqnonlin, Python in closed form (see CLAUDE.md,
    # orthogonal_regress): they agree to ~1e-6
    np.testing.assert_allclose([b, a], [REF["b"].item(), REF["a"].item()], rtol=1e-5)
    np.testing.assert_allclose([r, p], [REF["r"].item(), REF["p"].item()], rtol=1e-8)
    # bootstrap CIs: random in both, so only check they bracket the estimate
    assert bint[0] < b < bint[1] and aint[0] < a < aint[1]


def test_plotsqscatter_hist_slope_and_panels():
    x, y = REF["x"].ravel(), REF["y"].ravel()
    res = plotsqscatter_hist(x, y, xl=(-6, 6), rng=0)
    np.testing.assert_allclose([res.b, res.a], [REF["b"].item(), REF["a"].item()], rtol=1e-5)
    assert [ax.get_gid() for ax in res.fig.axes[:4]] == ["desc", "hist", "hist", "scatter"]


def test_brighter_matches_matlab():
    np.testing.assert_allclose(_brighter([1, 0, 0], 3), REF["br3"][1], atol=1e-12)
    np.testing.assert_allclose(_brighter3(np.array([[0, 0, 0], [1, 0, 0]])), REF["br3"], atol=1e-12)


def test_is_sk_member_empty_pattern_matches_nothing():
    got = is_sk_member(["m1s1r1", "m2s3r1", "m3s1r1"], ["", "m2"])
    np.testing.assert_array_equal(got, REF["sk"].ravel().astype(bool))
    assert not is_sk_member(["m1"], "").any()


def test_plot_scatter_cmap_and_shapes():
    rng = np.random.default_rng(0)
    x, y = rng.normal(size=40), rng.normal(size=40)
    grp = np.repeat([0, 1, 2, 3], 10).astype(float)
    cm = {4: [[234, 35, 47], [240, 101, 68], [250, 174, 93], [30, 30, 30]]}
    ax = plt.figure().gca()
    res = plot_scatter(x, y, grp, cmap=cm, ax=ax)
    # 3 < nGrp < 12: one hollow marker shape per group ('v*xo...')
    # handles are gscatter-style marker lines (MATLAB MarkerFaceColor 'none')
    np.testing.assert_allclose(matplotlib.colors.to_rgb(res.handles[0].get_color()), np.array(cm[4][0]) / 255)
    np.testing.assert_allclose(matplotlib.colors.to_rgb(res.handles[1].get_color()), np.array(cm[4][1]) / 255)
    assert [h.get_marker() for h in res.handles] == ["v", "*", "x", "o"]
    assert len(res.handles) == 4


def _toy_psth(n_g=2, n_tr=6, n_t=101):
    x = np.linspace(-1, 9, n_t)
    rng = np.random.default_rng(1)
    grp = np.repeat(np.arange(1, n_g + 1), n_tr // n_g).astype(float)
    rr = rng.normal(size=(n_tr, n_t)) + grp[:, None]
    mean = np.array([rr[grp == g].mean(0) for g in range(1, n_g + 1)])
    return Psth(x=x, mean=mean, sem=mean * 0, std=mean * 0, numel=mean * 0 + 3,
                gname=np.arange(1, n_g + 1, dtype=float), gnumel=np.full(n_g, n_tr // n_g, float),
                n_grp=np.full(n_g, float(n_tr // n_g)), rate_rsp=rr, grp=grp, grpid=grp.copy(),
                idx_sorted_by_num=np.arange(1, n_g + 1), cmap=np.zeros((n_g, 3)), n_color=n_g, resample_bin=1,
                event={"RewOn": np.array([7.0, 8.0][:n_g])})


def test_resample_psths_cmap():
    ps = {"m1s1r1e1u1": _toy_psth(), "m1s2r1e1u1": _toy_psth()}
    cm = {2: [[250, 174, 93], [240, 101, 68]]}
    fig = plt.figure()
    (ax_r, ax_p), pop, missing = resample_psths(ps, [5, 5], ax=fig.gca(), rng=0, cmap=cm, event_header=["RewOn"])
    cols = [tuple(np.round(ln.get_color(), 3)) for ln in ax_p.lines if len(ln.get_xdata()) > 2][:2]
    assert tuple(np.round(np.array(cm[2][0]) / 255, 3)) in cols


def test_filter_psth_group_filters_event_rows():
    p = _toy_psth()
    out = filter_psth_group(p, "argmax_gnumel")
    assert np.size(out.event["RewOn"]) == 1


def test_psth2rate_trial_data_shape():
    p = _toy_psth()
    p.ginfo = None
    mean_rate, trial_rate = psth2rate(p, None, np.array([0.0, 2.0]), trial_data=True, grp_idx=p.grpid)
    assert np.size(mean_rate) == 2
    trial_rate = np.ravel(trial_rate)
    assert trial_rate.size == p.rate_rsp.shape[0]
    # mean of a group's per-trial rates == that group's mean rate
    for g in (1, 2):
        np.testing.assert_allclose(trial_rate[p.grpid == g].mean(), np.ravel(mean_rate)[g - 1], rtol=1e-10)


def test_tabular_dataset_strips_leading_whitespace(tmp_path):
    f = tmp_path / "t.tsv"
    f.write_text("NAME\tA\tB\nTAG1\t m1s1r1\t  m2s1r1\n", encoding="utf-8")
    grid = load_tabular_dataset_info(str(f))
    assert grid[1][1:] == ["m1s1r1", "m2s1r1"]
