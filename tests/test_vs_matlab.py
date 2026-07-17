from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

from libtimeseries.align import train2array_varwinmd
from libtimeseries.avggrp import compute_avggrp_tnc
from libtimeseries.rate import compute_rate_md
from libtimeseries.statespace import analyze_state_space, ss2tcn, tcn2ss

FIXDIR = Path(__file__).parent / "fixtures"


@pytest.fixture(scope="module")
def synthetic_input():
    d = loadmat(FIXDIR / "synthetic_input.mat")
    return {
        "ts_resp": d["ts_resp"],
        "trigger": d["trigger"].ravel(),
        "trial_start": float(d["trial_start"].item()),
        "trial_end": float(d["trial_end"].item()),
        "grp": d["grp"].ravel(),
    }


def test_train2array_varwinmd_matches_matlab(synthetic_input):
    ref = loadmat(FIXDIR / "ref_align_rate.mat")
    sampling_rate = 1000.0
    t_event = np.round(synthetic_input["trigger"] / 1000.0 * sampling_rate)
    t_on = np.round(synthetic_input["trial_start"] / 1000.0 * sampling_rate)
    t_off = np.round(synthetic_input["trial_end"] / 1000.0 * sampling_rate)

    ar_aligned, t_time = train2array_varwinmd(synthetic_input["ts_resp"], t_event, t_on, t_off)

    np.testing.assert_allclose(t_time, ref["tTime"].ravel())
    np.testing.assert_allclose(ar_aligned, ref["arAligned"], rtol=1e-10, atol=1e-10)


def test_compute_rate_md_matches_matlab(synthetic_input):
    ref = loadmat(FIXDIR / "ref_align_rate.mat")
    x, rate_rsp, array_rsp, base_rate = compute_rate_md(
        "stream",
        synthetic_input["ts_resp"],
        synthetic_input["trigger"],
        synthetic_input["trial_start"],
        synthetic_input["trial_end"],
        sampling_rate=1000.0,
    )
    np.testing.assert_allclose(x, ref["x_rate"].ravel())
    np.testing.assert_allclose(rate_rsp, ref["rate_rsp"], rtol=1e-10, atol=1e-10)
    np.testing.assert_allclose(array_rsp, ref["array_rsp"], rtol=1e-10, atol=1e-10)


def test_compute_avggrp_tnc_matches_matlab(synthetic_input):
    rate_ref = loadmat(FIXDIR / "ref_align_rate.mat")
    ref = loadmat(FIXDIR / "ref_avggrp.mat")

    x = rate_ref["x_rate"].ravel()
    rate_rsp = rate_ref["rate_rsp"]
    grp = synthetic_input["grp"]

    psth = compute_avggrp_tnc(x, rate_rsp, grp)

    np.testing.assert_allclose(psth.x, ref["x"].ravel(), atol=1e-9)
    np.testing.assert_allclose(psth.gname, ref["gname"].ravel())
    np.testing.assert_allclose(psth.gnumel, ref["gnumel"].ravel())
    np.testing.assert_allclose(psth.n_grp, ref["n_grp"].ravel())
    np.testing.assert_allclose(psth.grpid, ref["grpid"].ravel())

    np.testing.assert_allclose(psth.mean, ref["mean_"], rtol=1e-8, atol=1e-8, equal_nan=True)
    np.testing.assert_allclose(psth.std, ref["std_"], rtol=1e-6, atol=1e-8, equal_nan=True)
    np.testing.assert_allclose(psth.sem, ref["sem_"], rtol=1e-6, atol=1e-8, equal_nan=True)
    np.testing.assert_allclose(psth.numel, ref["numel_"], rtol=1e-8, atol=1e-8, equal_nan=True)
    np.testing.assert_allclose(psth.rate_rsp, ref["rate_rsp_out"], rtol=1e-8, atol=1e-8, equal_nan=True)


def test_tcn2ss_matches_matlab():
    ref = loadmat(FIXDIR / "ref_tcn2ss.mat")
    rsp_tcn = ref["rspTCN"]
    ss = tcn2ss(rsp_tcn)
    np.testing.assert_allclose(ss, ref["ss_rsp_raw"], rtol=1e-10, atol=1e-10)

    back = ss2tcn(ss, rsp_tcn.shape)
    np.testing.assert_allclose(back, rsp_tcn, rtol=1e-10, atol=1e-10)


def _align_pca_signs(coef, score, ref_coef):
    """PCA component signs are arbitrary; flip Python's components/scores to
    match MATLAB's sign convention before comparing values."""
    signs = np.sign(np.sum(coef * ref_coef, axis=0))
    signs[signs == 0] = 1
    return coef * signs, score * signs


def test_analyze_state_space_matches_matlab():
    ss_ref = loadmat(FIXDIR / "ref_statespace.mat")
    pca_ref = loadmat(FIXDIR / "ref_pca.mat")
    rate_ref = loadmat(FIXDIR / "ref_align_rate.mat")
    avggrp_ref = loadmat(FIXDIR / "ref_avggrp.mat")

    rsp_tcn = ss_ref["rspTCN"]  # [Time, Cond, Neuron], already MATLAB-convention
    tick_time = ss_ref["tick_Time"].ravel()
    rate_rsp = rate_ref["rate_rsp"]
    grpid = avggrp_ref["grpid"].ravel()

    result = analyze_state_space(
        rsp_tcn,
        tick_time=tick_time,
        x_base=(-1.0, 0.0),
        rate_rsp=avggrp_ref["rate_rsp_out"],
        grpid=grpid,
        norm_method="zscore",
        show_individual=False,
    )

    np.testing.assert_allclose(result.mu, ss_ref["mu"].ravel(), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(result.sigma, ss_ref["sigma"].ravel(), rtol=1e-8, atol=1e-10)
    np.testing.assert_allclose(result.ss_rsp, ss_ref["ss_rsp2"], rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(result.rspTCN, ss_ref["rspTCN_norm"], rtol=1e-6, atol=1e-8)

    np.testing.assert_allclose(result.pairwise_dist.ravel(), ss_ref["pairwise_dist"].ravel(), rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(result.eucl_dist, ss_ref["eucl_dist"], rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(result.mahal_dist, ss_ref["mahal_dist"], rtol=1e-3, atol=1e-6)
    np.testing.assert_allclose(result.rdm, ss_ref["rdm"], rtol=1e-6, atol=1e-8)

    np.testing.assert_allclose(result.pca_latent, pca_ref["latent"].ravel(), rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(result.pca_explained, pca_ref["explained"].ravel(), rtol=1e-5, atol=1e-8)
    np.testing.assert_allclose(result.pca_mu, pca_ref["mu_pca"].ravel(), rtol=1e-6, atol=1e-8)

    coef_aligned, score_aligned = _align_pca_signs(result.pca_coef, result.pca_score, pca_ref["coef"])
    np.testing.assert_allclose(coef_aligned, pca_ref["coef"], rtol=1e-4, atol=1e-6)
    np.testing.assert_allclose(score_aligned, pca_ref["score"], rtol=1e-4, atol=1e-4)
