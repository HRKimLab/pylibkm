"""Options or option values that are not implemented must raise, never be
silently ignored (HRK rule, 2026-12-15). One test per gap found in the
2026-12-17 audit, plus get_panel_layout.m vs setfig(orient_f)."""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest
import scipy.io

from libpopulation.plotting import plot_bargrp, plot_scatter
from libtimeseries.avggrp import compute_avggrp
from libtimeseries.rate import ts2feature
from libtimeseries.statespace import cluster_psths
from libutil.setfig import _panel_layout, setfig

FIX = Path(__file__).parent / "fixtures"


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def test_panel_layout_matches_matlab_all_orients():
    R = scipy.io.loadmat(FIX / "ref_panel_layout.mat")["R"]
    for o in range(4):
        for n in range(1, 41):
            assert _panel_layout(n, o) == tuple(int(v) for v in R[o, n - 1]), (o, n)
    with pytest.raises(ValueError):
        _panel_layout(5, 4)


def test_setfig_uses_orient_f():
    setfig(5, orient_f=1)
    for _ in range(6):  # portrait 3x2
        from libutil.setfig import gna
        gna()
    with pytest.raises(IndexError):
        gna()


def test_plot_bargrp_unknown_eb_type_raises():
    _, ax = plt.subplots()
    with pytest.raises(ValueError, match="errorbar"):
        plot_bargrp(np.arange(6.0), np.array([1, 1, 1, 2, 2, 2.0]), eb_type="ci", ax=ax)


def test_plot_scatter_unknown_grp_zscore_raises():
    _, ax = plt.subplots()
    with pytest.raises(ValueError, match="grp_zscore"):
        plot_scatter(np.arange(6.0), np.arange(6.0), np.ones(6), grp_zscore="xmean", ax=ax)


def test_compute_avggrp_unknown_estimator_raises():
    rr = np.random.default_rng(0).normal(size=(6, 20))
    with pytest.raises(ValueError, match="estimator"):
        compute_avggrp(np.arange(20) / 10, rr, np.array([1, 1, 1, 2, 2, 2.0]), estimator="median")


def test_ts2feature_unknown_mode_raises():
    with pytest.raises(ValueError, match="mode"):
        ts2feature(np.array([10.0]), np.array([0.0]), -100, 100, "peak")


def test_cluster_psths_has_no_ax_option():
    with pytest.raises(TypeError):
        cluster_psths(np.zeros((5, 10)), ax=object())


def test_load_population_data_directory_summary_raises(tmp_path):
    from libbigtable.population_data import ResultSpec, load_population_data

    spec = ResultSpec(ext="mat", header=["a"], summary="trial_data\\")
    with pytest.raises(NotImplementedError, match="per-unit"):
        load_population_data([1], [[1]], [spec], analysis_root=tmp_path)


def test_plot_psth_xcorr_averages_by_grp():
    from libtimeseries.population import plot_psth_xcorr

    x = np.linspace(-1, 2, 31)
    ps = {}
    for k, mid in enumerate([1, 1, 2, 2], start=1):
        rr = np.sin(x * k)[None, :] + np.random.default_rng(k).normal(size=(5, x.size))
        ps[f"m{mid}s{k}r1"] = compute_avggrp(x, rr, np.ones(5))
    _, _, fig1, _ = plot_psth_xcorr(ps, grp=[1, 1, 2, 2])
    ax_pop = fig1.axes[1]
    assert len([ln for ln in ax_pop.lines if ln.get_xydata().shape[0] > 2]) >= 2  # one mean line per grp
