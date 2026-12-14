"""plot_timecourse(..., test_diff=True) vs real MATLAB.

ref_testdiff.mat: psth.x/pDiff/pBaseDiff from the real plot_timecourse.m on
sample_session.mat, demo_timecourse_data_analysis.m lines 118 (case 04,
'stream') and 267 (case 14, position covariate), both with 'test_diff', 1.
"""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
from scipy.io import loadmat

ROOT = Path(__file__).resolve().parents[2]
FIX = ROOT / "tests" / "fixtures" / "ref_testdiff.mat"
SAMPLE = Path(r"Z:\km_lab\libkm\libtimeseries\sample_session.mat")

requires_sample = pytest.mark.skipif(not SAMPLE.exists(), reason="sample_session.mat not reachable")


@requires_sample
@pytest.mark.parametrize("tag", ["04", "14"])
def test_test_diff_matches_matlab(tag):
    sys.path.insert(0, str(ROOT / "demo"))
    from demo_timecourse_data_analysis import load_session
    from libtimeseries.plot_timecourse import plot_timecourse

    m = loadmat(FIX)
    _, _, _, da, expcond, position, event = load_session()
    dt = "stream" if tag == "04" else position
    ps = plot_timecourse(dt, da, event["VSTIM_ON_CD"], -2000, event["REWARD_CD"] + 3000, expcond,
                         test_diff=True).psth
    plt.close("all")
    np.testing.assert_allclose(np.ravel(ps.x), m["x" + tag].ravel(), rtol=0, atol=1e-12)
    for py, mt in ((np.atleast_2d(ps.pDiff), m["pDiff" + tag]), (np.asarray(ps.pBaseDiff), m["pBase" + tag])):
        py = np.asarray(py, float)
        np.testing.assert_array_equal(np.isnan(py), np.isnan(mt))
        np.testing.assert_allclose(py, mt, rtol=1e-10, atol=1e-14, equal_nan=True)


def test_signrank_all_zero_is_one():
    from libpopulation.stats import signrank

    assert signrank(np.zeros(5)) == 1.0
    assert signrank(np.zeros(20)) == 1.0  # MATLAB: 1; scipy alone: NaN


# ref_testdiff_variants.mat: real rate_rsp (sample_session.mat DA sensor aligned to VStimOn,
# -2..3 s, win_len 100, via MATLAB compute_rate) run through the real compute_avggrp.m with
# test_bin=10. Paired cases keep the first 27 trials of each expcond group; case 6 (3-group
# paired, friedman) passes only those 81 trials since MATLAB crashes on leftover NaN-group trials.
VARIANTS = [(1, "par", "unpaired", "g3"), (2, "par", "unpaired", "g2"), (3, "nonpar", "unpaired", "g2"),
            (4, "nonpar", "paired", "g2p"), (5, "par", "paired", "g2p"), (6, "nonpar", "paired", "g6")]


@pytest.mark.parametrize("k,test_type,btw,g", VARIANTS)
def test_compute_avggrp_test_variants_match_matlab(k, test_type, btw, g):
    from libtimeseries.avggrp import compute_avggrp

    m = loadmat(ROOT / "tests" / "fixtures" / "ref_testdiff_variants.mat")
    rr = m["rr6"] if g == "g6" else m["rate_rsp"]
    p = compute_avggrp(m["x_in"].ravel(), rr, m[g].ravel(), test_diff=True, test_type=test_type,
                       btw_grp_test=btw, test_bin=10)
    for py, mt in ((np.atleast_2d(p.pDiff), m[f"pDiff{k}"]), (np.asarray(p.pBaseDiff), m[f"pBase{k}"])):
        py = np.asarray(py, float)
        np.testing.assert_array_equal(np.isnan(py), np.isnan(mt))
        np.testing.assert_allclose(py, mt, rtol=1e-10, atol=1e-14, equal_nan=True)


# ref_anovarm_fdr_roc.mat: same real rate_rsp as above through the real compute_avggrp.m
# (km_export anova_rm.m / fdr_bh.m / UchidaLab auROC.m on the path), test_bin=10.
RFR = [(1, "rr6", "g6", dict(test_diff=True, test_type="par", btw_grp_test="paired")),  # anova_rm
       (2, "rate_rsp", "g3", dict(test_diff=True, test_type="nonpar", FDR=0.05)),
       (3, "rate_rsp", "g2", dict(test_diff=True, test_type="par", FDR=0.05)),
       (4, "rate_rsp", "g3", dict(roc=True)),
       (5, "rate_rsp", "g3", dict(roc=True, roc_base_grpid=1)),
       (6, "rate_rsp", "g3", dict(roc=True, x_base=-0.5))]


@pytest.mark.parametrize("k,rr,g,kw", RFR)
def test_anova_rm_fdr_roc_match_matlab(k, rr, g, kw):
    from libtimeseries.avggrp import compute_avggrp

    m = loadmat(ROOT / "tests" / "fixtures" / "ref_anovarm_fdr_roc.mat")
    p = compute_avggrp(m["x_in"].ravel(), m[rr], m[g].ravel(), test_bin=10, **kw)
    pairs = [(p.roc, m[f"roc{k}"])] if kw.get("roc") else [(np.atleast_2d(p.pDiff), m[f"pDiff{k}"]),
                                                           (p.pBaseDiff, m[f"pBase{k}"])]
    for py, mt in pairs:
        py = np.asarray(py, float)
        np.testing.assert_array_equal(np.isnan(py), np.isnan(mt))
        np.testing.assert_allclose(py, mt, rtol=1e-10, atol=1e-12, equal_nan=True)


def test_plot_timecourse_roc2_overlay():
    from libtimeseries.plot_timecourse import plot_timecourse

    rng = np.random.default_rng(0)
    ts = rng.normal(size=(1, 20000))
    trig = np.arange(1000, 19000, 1000.0)
    r = plot_timecourse("stream", ts.ravel(), trig, -500, 500, np.r_[np.ones(9), 2 * np.ones(9)], roc=2)
    assert r.psth.roc.shape == (2, r.psth.x.size)
    assert any(a.get_ylabel() == "auROC" for a in r.axes[1].figure.axes)
    plt.close("all")


# ref_testdiff_events.mat: real plot_timecourse.m on sample_session.mat aligned to different
# events, grp=expcond, 'test_diff',1 (+ FDR 0.05 except DA_Reward_noFDR). Keys: x_/pDiff_/pBase_<name>.
EVENT_CASES = [("DA_VStimOn_FDR", "stream", "da", "VSTIM_ON_CD", -2000, 3000, dict(FDR=0.05)),
               ("DA_Reward_FDR", "stream", "da", "REWARD_CD", -3000, 3000, dict(FDR=0.05)),
               ("DA_Reward_noFDR", "stream", "da", "REWARD_CD", -3000, 3000, {}),
               ("DA_TrialStart_FDR", "stream", "da", "TRIAL_START_CD", -1000, 4000, dict(FDR=0.05)),
               ("lick_Reward_FDR", "timestamp", "lick", "REWARD_CD", -3000, 3000, dict(FDR=0.05)),
               ("speed_VStimOff_par_FDR", "stream", "speed", "VSTIM_OFF_CD", -2000, 2000,
                dict(FDR=0.05, test_type="par"))]


@requires_sample
@pytest.mark.parametrize("name,dt,dk,ev,t0,t1,kw", EVENT_CASES)
def test_plot_timecourse_events_fdr_match_matlab(name, dt, dk, ev, t0, t1, kw):
    sys.path.insert(0, str(ROOT / "demo"))
    from demo_timecourse_data_analysis import load_session
    from libtimeseries.plot_timecourse import plot_timecourse

    m = loadmat(ROOT / "tests" / "fixtures" / "ref_testdiff_events.mat")
    _, lick, speed, da, expcond, _, event = load_session()
    data = dict(da=da, lick=lick, speed=speed)[dk]
    ps = plot_timecourse(dt, data, event[ev], t0, t1, expcond, test_diff=True, **kw).psth
    plt.close("all")
    np.testing.assert_allclose(np.ravel(ps.x), m["x_" + name].ravel(), rtol=0, atol=1e-12)
    for py, mt in ((np.atleast_2d(ps.pDiff), m["pDiff_" + name]), (np.asarray(ps.pBaseDiff), m["pBase_" + name])):
        py = np.asarray(py, float)
        np.testing.assert_array_equal(np.isnan(py), np.isnan(mt))
        np.testing.assert_allclose(py, mt, rtol=1e-10, atol=1e-12, equal_nan=True)


# ref_mpsths_testdiff.mat: real plot_mpsths.m on GCaMP_TrialOn.mat (8 sessions, 3 groups);
# case 1 = defaults (test_diff=1, nonpar, paired -> friedman), case 2 = test_type 'par',
# x_base [-1 0] (paired -> anova_rm).
GCAMP = Path(r"Z:\km_lab\libkm\libtimeseries\GCaMP_TrialOn.mat")


@pytest.mark.skipif(not GCAMP.exists(), reason="GCaMP_TrialOn.mat not reachable")
@pytest.mark.parametrize("k,kw", [(1, {}), (2, dict(test_type="par", x_base=[-1, 0]))])
def test_plot_mpsths_test_diff_matches_matlab(k, kw):
    sys.path.insert(0, str(ROOT / "demo"))
    from demo_timecourse_data_analysis import load_gcamp_population
    from libtimeseries.population import plot_mpsths

    m = loadmat(ROOT / "tests" / "fixtures" / "ref_mpsths_testdiff.mat")
    a, _ = plot_mpsths(load_gcamp_population(), **kw)
    plt.close("all")
    np.testing.assert_allclose(np.ravel(a.x), m[f"x{k}"].ravel(), rtol=0, atol=1e-12)
    for py, mt in ((np.atleast_2d(a.pDiff), m[f"pDiff{k}"]), (np.asarray(a.pBaseDiff), m[f"pBase{k}"])):
        py = np.asarray(py, float)
        np.testing.assert_array_equal(np.isnan(py), np.isnan(mt))
        np.testing.assert_allclose(py, mt, rtol=1e-10, atol=1e-12, equal_nan=True)
