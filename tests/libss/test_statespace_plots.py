"""analyze_state_space / analyze_state_space_tnc plot=True (MATLAB's
'Population responses' + trajectory figures), and two MATLAB-parity fixes
found while adding them: a one-condition RDM is 1x1 (MATLAB corr), and the
Mahalanobis baseline fit drops NaN rows like fitgmdist."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from libtimeseries.statespace import analyze_state_space, analyze_state_space_tnc


@pytest.fixture(autouse=True)
def _close():
    plt.close("all")
    yield
    plt.close("all")


def _tcn(n_time=60, n_cond=3, n_neuron=8, seed=0):
    return np.random.default_rng(seed).standard_normal((n_time, n_cond, n_neuron))


def test_plot_false_draws_nothing():
    res = analyze_state_space(_tcn())
    assert res.fig_pop is None and res.ax_traj is None
    assert plt.get_fignums() == []


def test_plot_true_population_figure_panels():
    tick = np.linspace(-0.5, 1.0, 60)
    res = analyze_state_space(_tcn(), tick_time=tick, plot=True, grp_label=["a", "b", "c"])
    titles = [ax.get_title() for ax in res.fig_pop.axes]
    for t in ("Pairwise distance (3 pairs)", "Euclidean dist.", "Mahalanobis dist.", "RDM (1-rho)",
              "PCA, variance explained", "PCA, |coef|"):
        assert t in titles
    assert res.fig_pop._suptitle.get_text() == "Population responses, norm. by zscore"
    assert [t.get_text() for t in res.ax_traj.get_legend().get_texts()] == ["a", "b", "c"]


def test_i_cond_limits_trajectory():
    res = analyze_state_space(_tcn(), plot=True, i_cond=[0, 2])
    assert len(res.ax_traj.get_legend().get_texts()) == 2


def test_traj_cmap_size_checked():
    with pytest.raises(ValueError):
        analyze_state_space(_tcn(), traj_cmap=np.zeros((2, 3)))


def test_unknown_dim_method_raises():
    with pytest.raises(NotImplementedError):
        analyze_state_space(_tcn(), dim_method="tsne")


def test_one_condition_rdm_is_1x1():
    res = analyze_state_space(_tcn(n_cond=1), plot=True)
    assert res.rdm.shape == (1, 1) and res.rdm[0, 0] == pytest.approx(0)


def test_mahalanobis_ignores_nan_baseline_rows():
    rng = np.random.default_rng(1)
    n_time, n_neuron, n_trial = 40, 3, 30
    tick = np.linspace(-1, 1, n_time)
    rate = rng.standard_normal((n_time, n_neuron, n_trial))
    grpid = np.ones(n_trial)
    tcn = rate.mean(axis=2)[:, None, :]
    ok = analyze_state_space(tcn, tick_time=tick, rate_rsp=rate, grpid=grpid, norm_method="none")
    rate_nan = rate.copy()
    rate_nan[:, :, 0] = np.nan  # a trial with no data, as when the window starts before the recording
    res = analyze_state_space(tcn, tick_time=tick, rate_rsp=rate_nan, grpid=grpid, norm_method="none")
    assert np.all(np.isfinite(res.mahal_dist))
    # same as fitting on the remaining trials only
    ref = analyze_state_space(tcn, tick_time=tick, rate_rsp=rate[:, :, 1:], grpid=grpid[1:], norm_method="none")
    np.testing.assert_allclose(res.mahal_dist, ref.mahal_dist)
    assert np.all(np.isfinite(ok.mahal_dist))


def test_tnc_plot_true():
    rsp_tnc = _tcn().transpose(0, 2, 1)
    res = analyze_state_space_tnc(rsp_tnc, plot=True, cond_label=["x", "y", "z"])
    titles = [ax.get_title() for ax in res.fig_pop.axes]
    assert "RDM (1-rho)" in titles and "PCA, |coef|" in titles
    assert [t.get_text() for t in res.ax_traj.get_legend().get_texts()] == ["x", "y", "z"]
