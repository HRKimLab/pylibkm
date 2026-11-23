from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

from libtimeseries.align import train2array_fixwin, train2array_varwin, train2array_varwinmd, ts2array
from libtimeseries.avggrp import compute_avggrp, compute_avggrp_tnc
from libtimeseries.plot_timecourse import compute_events_on_psth, get_plot_range
from libtimeseries.rate import compute_psth, compute_rate, compute_rate_md, conv2rate, stream2rate, ts2rate
from libtimeseries.statespace import analyze_state_space, ss2tcn, tcn2ss

FIXDIR = Path(__file__).parent.parent / "fixtures"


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


# --- non-MD (single-channel) sibling pipeline -------------------------------


@pytest.fixture(scope="module")
def synthetic_input_nonmd():
    d = loadmat(FIXDIR / "synthetic_input_nonmd.mat")
    return {
        "ts_resp_stream": d["ts_resp_stream"].ravel(),
        "ts_resp_complex": d["ts_resp_complex"].ravel(),
        "ts_resp_ts": d["ts_resp_ts"].ravel(),
        "covariate": d["covariate"].ravel(),
        "trigger": d["trigger"].ravel(),
        "trial_start": float(d["trial_start"].item()),
        "trial_end": float(d["trial_end"].item()),
        "grp": d["grp"].ravel(),
        "win_len": int(d["win_len"].item()),
        "hist_bin": int(d["hist_bin"].item()),
    }


def test_train2array_varwin_matches_matlab(synthetic_input_nonmd):
    d = synthetic_input_nonmd
    ref = loadmat(FIXDIR / "ref_nonmd_align_rate.mat")
    ar, t_time = train2array_varwin(d["ts_resp_stream"], d["trigger"], d["trial_start"], d["trial_end"])
    np.testing.assert_allclose(t_time, ref["tVarwin"].ravel())
    np.testing.assert_allclose(ar, ref["arVarwin"], rtol=1e-10, atol=1e-10, equal_nan=True)


def test_train2array_fixwin_matches_matlab(synthetic_input_nonmd):
    d = synthetic_input_nonmd
    ref = loadmat(FIXDIR / "ref_nonmd_align_rate.mat")
    ar, t_time = train2array_fixwin(d["ts_resp_stream"], d["trigger"], (d["trial_start"], d["trial_end"]))
    np.testing.assert_allclose(t_time, ref["tFixwin"].ravel())
    np.testing.assert_allclose(ar, ref["arFixwin"], rtol=1e-10, atol=1e-10, equal_nan=True)


def test_ts2array_matches_matlab(synthetic_input_nonmd):
    d = synthetic_input_nonmd
    ref = loadmat(FIXDIR / "ref_nonmd_align_rate.mat")
    x, array_rsp, n_resp = ts2array(
        d["ts_resp_ts"], d["trigger"], d["trial_start"] - d["win_len"], d["trial_end"] + d["win_len"]
    )
    np.testing.assert_allclose(x, ref["x_ts2arr"].ravel())
    np.testing.assert_allclose(array_rsp, ref["arr_ts2arr"], rtol=1e-10, atol=1e-10, equal_nan=True)
    np.testing.assert_allclose(n_resp, ref["n_resp"].ravel())


def test_compute_rate_stream_matches_matlab(synthetic_input_nonmd):
    d = synthetic_input_nonmd
    ref = loadmat(FIXDIR / "ref_nonmd_align_rate.mat")
    x, rate_rsp, array_rsp, base_rate = compute_rate(
        "stream", d["ts_resp_stream"], d["trigger"], d["trial_start"], d["trial_end"]
    )
    np.testing.assert_allclose(x, ref["x_stream"].ravel())
    np.testing.assert_allclose(rate_rsp, ref["rate_stream"], rtol=1e-10, atol=1e-10, equal_nan=True)
    np.testing.assert_allclose(array_rsp, ref["array_stream"], rtol=1e-10, atol=1e-10, equal_nan=True)


def test_compute_rate_stream_2d_matches_matlab(synthetic_input_nonmd):
    d = synthetic_input_nonmd
    ref = loadmat(FIXDIR / "ref_nonmd_align_rate.mat")
    x, rate_rsp, array_rsp, base_rate = compute_rate(
        "stream_2D", d["ts_resp_complex"], d["trigger"], d["trial_start"], d["trial_end"]
    )
    np.testing.assert_allclose(x, ref["x_s2d"].ravel())
    np.testing.assert_allclose(rate_rsp.real, ref["rate_s2d_real"], rtol=1e-10, atol=1e-10, equal_nan=True)
    np.testing.assert_allclose(rate_rsp.imag, ref["rate_s2d_imag"], rtol=1e-10, atol=1e-10, equal_nan=True)
    np.testing.assert_allclose(array_rsp.real, ref["array_s2d_real"], rtol=1e-10, atol=1e-10, equal_nan=True)
    np.testing.assert_allclose(array_rsp.imag, ref["array_s2d_imag"], rtol=1e-10, atol=1e-10, equal_nan=True)


def test_compute_rate_timestamp_matches_matlab(synthetic_input_nonmd):
    d = synthetic_input_nonmd
    ref = loadmat(FIXDIR / "ref_nonmd_align_rate.mat")
    x, rate_rsp, array_rsp, base_rate = compute_rate(
        "timestamp", d["ts_resp_ts"], d["trigger"], d["trial_start"], d["trial_end"], win_len=d["win_len"]
    )
    np.testing.assert_allclose(x, ref["x_ts"].ravel())
    np.testing.assert_allclose(rate_rsp, ref["rate_ts"], rtol=1e-8, atol=1e-8, equal_nan=True)
    np.testing.assert_allclose(array_rsp, ref["array_ts"], rtol=1e-10, atol=1e-10, equal_nan=True)


def test_compute_rate_numeric_matches_matlab(synthetic_input_nonmd):
    d = synthetic_input_nonmd
    ref = loadmat(FIXDIR / "ref_nonmd_align_rate.mat")
    x, rate_rsp, array_rsp, base_rate = compute_rate(
        d["covariate"], d["ts_resp_stream"], d["trigger"], d["trial_start"], d["trial_end"]
    )
    np.testing.assert_allclose(x, ref["x_num"].ravel(), rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(rate_rsp, ref["rate_num"], rtol=1e-8, atol=1e-8, equal_nan=True)


def test_compute_psth_matches_matlab(synthetic_input_nonmd):
    d = synthetic_input_nonmd
    ref = loadmat(FIXDIR / "ref_nonmd_align_rate.mat")
    n_hist, hist_edges = compute_psth(
        d["ts_resp_ts"], d["trigger"], d["trial_start"], d["trial_end"], d["hist_bin"]
    )
    np.testing.assert_allclose(hist_edges, ref["histEdges"].ravel())
    np.testing.assert_allclose(n_hist, ref["nHist"].ravel())


def test_compute_avggrp_matches_matlab(synthetic_input_nonmd):
    d = synthetic_input_nonmd
    rate_ref = loadmat(FIXDIR / "ref_nonmd_align_rate.mat")
    ref = loadmat(FIXDIR / "ref_nonmd_avggrp.mat")

    x = rate_ref["x_stream"].ravel()
    rate_rsp = rate_ref["rate_stream"]
    psth = compute_avggrp(x, rate_rsp, d["grp"])

    np.testing.assert_allclose(psth.x, ref["x_psth"].ravel(), atol=1e-9)
    np.testing.assert_allclose(psth.gname, ref["gname"].ravel())
    np.testing.assert_allclose(psth.gnumel, ref["gnumel"].ravel())
    np.testing.assert_allclose(psth.n_grp, ref["n_grp"].ravel())
    np.testing.assert_allclose(psth.grpid, ref["grpid"].ravel())
    np.testing.assert_allclose(psth.idx_sorted_by_num, ref["idx_sorted_by_num"].ravel())

    np.testing.assert_allclose(psth.mean, ref["mean_"], rtol=1e-8, atol=1e-8, equal_nan=True)
    np.testing.assert_allclose(psth.std, ref["std_"], rtol=1e-6, atol=1e-8, equal_nan=True)
    np.testing.assert_allclose(psth.sem, ref["sem_"], rtol=1e-6, atol=1e-8, equal_nan=True)
    np.testing.assert_allclose(psth.numel, ref["numel_"], rtol=1e-8, atol=1e-8, equal_nan=True)
    np.testing.assert_allclose(psth.rate_rsp, ref["rate_rsp_out"], rtol=1e-8, atol=1e-8, equal_nan=True)


# --- non-MD edge cases: NaN triggers, base_sub_win forms, stream_lineplot, --
# --- short-window (no-smoothing) timestamp, percentile estimator, distance_edge


@pytest.fixture(scope="module")
def edge_ref():
    return loadmat(FIXDIR / "ref_nonmd_edge.mat")


def test_train2array_varwin_nan_trigger_matches_matlab(edge_ref):
    ref = edge_ref
    ts_resp_stream = ref["ts_resp_stream1"].ravel()
    trigger = ref["trigger1"].ravel()
    trial_start = float(ref["trial_start1"].item())
    trial_end = float(ref["trial_end1"].item())

    ar, t_time = train2array_varwin(ts_resp_stream, trigger, trial_start, trial_end)
    np.testing.assert_allclose(t_time, ref["tVarwin1"].ravel())
    np.testing.assert_allclose(ar, ref["arVarwin1"], rtol=1e-10, atol=1e-10, equal_nan=True)
    # the invalid (NaN-trigger) trial row should be entirely NaN
    assert np.all(np.isnan(ar[2, :]))


def test_ts2array_nan_trigger_matches_matlab(edge_ref):
    ref = edge_ref
    ts_resp_ts = ref["ts_resp_ts1"].ravel()
    trigger = ref["trigger1"].ravel()
    trial_start = float(ref["trial_start1"].item())
    trial_end = float(ref["trial_end1"].item())

    x, array_rsp, n_resp = ts2array(ts_resp_ts, trigger, trial_start - 60, trial_end + 60)
    np.testing.assert_allclose(x, ref["x_ts2arr1"].ravel())
    np.testing.assert_allclose(array_rsp, ref["arr_ts2arr1"], rtol=1e-10, atol=1e-10, equal_nan=True)
    np.testing.assert_allclose(n_resp, ref["n_resp1"].ravel(), equal_nan=True)
    assert np.isnan(n_resp[2])


def test_compute_rate_stream_nan_trigger_matches_matlab(edge_ref):
    ref = edge_ref
    ts_resp_stream = ref["ts_resp_stream1"].ravel()
    trigger = ref["trigger1"].ravel()
    trial_start = float(ref["trial_start1"].item())
    trial_end = float(ref["trial_end1"].item())

    x, rate_rsp, array_rsp, base_rate = compute_rate("stream", ts_resp_stream, trigger, trial_start, trial_end)
    np.testing.assert_allclose(x, ref["x_stream1"].ravel())
    np.testing.assert_allclose(rate_rsp, ref["rate_stream1"], rtol=1e-10, atol=1e-10, equal_nan=True)
    assert np.all(np.isnan(rate_rsp[2, :]))


def test_compute_rate_timestamp_nan_trigger_matches_matlab(edge_ref):
    ref = edge_ref
    ts_resp_ts = ref["ts_resp_ts1"].ravel()
    trigger = ref["trigger1"].ravel()
    trial_start = float(ref["trial_start1"].item())
    trial_end = float(ref["trial_end1"].item())

    x, rate_rsp, array_rsp, base_rate = compute_rate(
        "timestamp", ts_resp_ts, trigger, trial_start, trial_end, win_len=60
    )
    np.testing.assert_allclose(x, ref["x_ts1"].ravel())
    np.testing.assert_allclose(rate_rsp, ref["rate_ts1"], rtol=1e-8, atol=1e-8, equal_nan=True)
    assert np.all(np.isnan(rate_rsp[2, :]))


def test_compute_avggrp_nan_grp_matches_matlab(edge_ref):
    ref = edge_ref
    x = ref["x_stream1"].ravel()
    rate_rsp = ref["rate_stream1"]
    grp = ref["grp1"].ravel()

    psth = compute_avggrp(x, rate_rsp, grp)
    np.testing.assert_allclose(psth.grpid, ref["grpid_nan"].ravel(), equal_nan=True)
    np.testing.assert_allclose(psth.gnumel, ref["gnumel_nan"].ravel())
    np.testing.assert_allclose(psth.mean, ref["mean_nan"], rtol=1e-8, atol=1e-8, equal_nan=True)
    np.testing.assert_allclose(psth.numel, ref["numel_nan"], rtol=1e-8, atol=1e-8, equal_nan=True)
    # the NaN-trigger trial should never count toward any group
    assert np.isnan(psth.grpid[2])


def test_compute_rate_base_sub_win_fixed_window_matches_matlab(edge_ref):
    ref = edge_ref
    ts_resp_stream = ref["ts_resp_stream1"].ravel()
    trigger = ref["trigger1"].ravel()
    trial_start = float(ref["trial_start1"].item())
    trial_end = float(ref["trial_end1"].item())

    x, rate_rsp, array_rsp, base_rate = compute_rate(
        "stream", ts_resp_stream, trigger, trial_start, trial_end, base_sub_win=np.array([-0.25, -0.1])
    )
    np.testing.assert_allclose(x, ref["x_bsw"].ravel())
    np.testing.assert_allclose(rate_rsp, ref["rate_bsw"], rtol=1e-8, atol=1e-8, equal_nan=True)
    np.testing.assert_allclose(base_rate, ref["base_bsw"].ravel(), rtol=1e-8, atol=1e-8, equal_nan=True)


def test_compute_rate_base_sub_win_per_trial_matches_matlab(edge_ref):
    ref = edge_ref
    ts_resp_stream = ref["ts_resp_stream1"].ravel()
    trigger = ref["trigger1"].ravel()
    trial_start = float(ref["trial_start1"].item())
    trial_end = float(ref["trial_end1"].item())
    per_trial_base = ref["per_trial_base"].ravel()

    x, rate_rsp, array_rsp, base_rate = compute_rate(
        "stream", ts_resp_stream, trigger, trial_start, trial_end, base_sub_win=per_trial_base
    )
    np.testing.assert_allclose(x, ref["x_bsw2"].ravel())
    np.testing.assert_allclose(rate_rsp, ref["rate_bsw2"], rtol=1e-8, atol=1e-8, equal_nan=True)
    np.testing.assert_allclose(base_rate, ref["base_bsw2"].ravel())


def test_compute_rate_stream_lineplot_matches_matlab(edge_ref):
    ref = edge_ref
    ts_resp_stream = ref["ts_resp_stream1"].ravel()
    trigger = ref["trigger1"].ravel()
    trial_start = float(ref["trial_start1"].item())
    trial_end = float(ref["trial_end1"].item())

    x, rate_rsp, array_rsp, base_rate = compute_rate(
        "stream_lineplot", ts_resp_stream, trigger, trial_start, trial_end
    )
    np.testing.assert_allclose(x, ref["x_slp"].ravel())
    np.testing.assert_allclose(rate_rsp, ref["rate_slp"], rtol=1e-10, atol=1e-10, equal_nan=True)


def test_compute_rate_timestamp_short_window_no_smoothing_matches_matlab(edge_ref):
    """trial_end - trial_start <= 200ms should skip smoothing entirely."""
    ref = edge_ref
    ts_resp_ts = ref["ts_resp_ts1"].ravel()
    trigger_clean = ref["trigger_clean"].ravel()
    trial_start = float(ref["trial_start_short"].item())
    trial_end = float(ref["trial_end_short"].item())

    x, rate_rsp, array_rsp, base_rate = compute_rate(
        "timestamp", ts_resp_ts, trigger_clean, trial_start, trial_end, win_len=60
    )
    np.testing.assert_allclose(x, ref["x_short"].ravel())
    np.testing.assert_allclose(rate_rsp, ref["rate_short"], rtol=1e-10, atol=1e-10, equal_nan=True)
    # no-smoothing branch: rate_rsp is just array_rsp * 1000
    np.testing.assert_allclose(rate_rsp, array_rsp * 1000, rtol=1e-10, atol=1e-10, equal_nan=True)


def test_compute_avggrp_percentile_estimator_matches_matlab(synthetic_input_nonmd, edge_ref):
    # ref_nonmd_edge.mat's percentile-estimator scenario was generated from
    # the exact same rng(0) MATLAB sequence as synthetic_input_nonmd.mat
    # (same generation order), so its clean (no-NaN) 'stream' data is reused
    # here rather than duplicating it into a second fixture.
    d = synthetic_input_nonmd
    x, rate_rsp, array_rsp, base_rate = compute_rate(
        "stream", d["ts_resp_stream"], d["trigger"], d["trial_start"], d["trial_end"]
    )
    psth = compute_avggrp(x, rate_rsp, d["grp"], estimator=25)
    np.testing.assert_allclose(psth.mean, edge_ref["mean_p25"], rtol=1e-6, atol=1e-8, equal_nan=True)


def test_compute_rate_numeric_distance_edge_matches_matlab(synthetic_input_nonmd, edge_ref):
    d = synthetic_input_nonmd
    custom_edges = edge_ref["custom_edges"].ravel()
    x, rate_rsp, array_rsp, base_rate = compute_rate(
        d["covariate"],
        d["ts_resp_stream"],
        d["trigger"],
        d["trial_start"],
        d["trial_end"],
        distance_edge=custom_edges,
    )
    np.testing.assert_allclose(x, edge_ref["x_de"].ravel(), rtol=1e-8, atol=1e-8)
    np.testing.assert_allclose(rate_rsp, edge_ref["rate_de"], rtol=1e-8, atol=1e-8, equal_nan=True)


def test_compute_avggrp_single_valid_sample_std_is_zero():
    """MATLAB's std/nanstd special-cases a single-element vector to 0 (not
    NaN); avggrp.py replicates that instead of numpy's ddof=1 nanstd NaN."""
    x = np.array([0.0, 1.0])
    rate_rsp = np.array([[1.0, 2.0], [np.nan, 4.0]])  # trial 2 invalid at t=0
    grp = np.array([1.0, 1.0])
    psth = compute_avggrp(x, rate_rsp, grp, valid_x_crit=0.0, resample_bin=1)
    assert psth.std[0, 0] == 0.0
    assert not np.isnan(psth.sem[0, 0])


# --- plot_timecourse.py's data-transform helpers (ts2rate/stream2rate/conv2rate,
# --- get_plot_range, compute_events_on_psth) -- the rest of plot_timecourse.py
# --- (image_continuous_array, plot_raster_array, plot_psma, etc.) only draws to
# --- a matplotlib axis with no numeric return value to compare against MATLAB
# --- the same way; those were validated visually (see demo/).


@pytest.fixture(scope="module")
def helper_rate_ref():
    return loadmat(FIXDIR / "ref_helper_rate.mat")


def test_ts2rate_single_window_matches_matlab(helper_rate_ref):
    ref = helper_rate_ref
    ts = ref["ts"].ravel()
    onset, offset = ref["onset1"].ravel(), ref["offset1"].ravel()
    rate = ts2rate(ts, onset, offset)
    np.testing.assert_allclose(rate, ref["rate_ts_single"].ravel(), rtol=1e-10, atol=1e-10)


def test_ts2rate_multi_window_matches_matlab(helper_rate_ref):
    ref = helper_rate_ref
    ts = ref["ts"].ravel()
    onset, offset = ref["onset5"].ravel(), ref["offset5"].ravel()
    rate = ts2rate(ts, onset, offset)
    np.testing.assert_allclose(rate, ref["rate_ts_multi"].ravel(), rtol=1e-10, atol=1e-10)


def test_ts2rate_nan_window_matches_matlab(helper_rate_ref):
    ref = helper_rate_ref
    ts = ref["ts"].ravel()
    onset, offset = ref["onset_nan"].ravel(), ref["offset_nan"].ravel()
    rate = ts2rate(ts, onset, offset)
    np.testing.assert_allclose(rate, ref["rate_ts_nan"].ravel(), rtol=1e-10, atol=1e-10, equal_nan=True)


def test_stream2rate_single_window_matches_matlab(helper_rate_ref):
    ref = helper_rate_ref
    stream = ref["stream"].ravel()
    onset, offset = ref["onset1"].ravel(), ref["offset1"].ravel()
    rate = stream2rate(stream, onset, offset)
    np.testing.assert_allclose(rate, ref["rate_stream_single"].ravel(), rtol=1e-10, atol=1e-10)


def test_stream2rate_multi_window_matches_matlab(helper_rate_ref):
    ref = helper_rate_ref
    stream = ref["stream"].ravel()
    onset, offset = ref["onset5"].ravel(), ref["offset5"].ravel()
    rate = stream2rate(stream, onset, offset)
    np.testing.assert_allclose(rate, ref["rate_stream_multi"].ravel(), rtol=1e-10, atol=1e-10)


def test_stream2rate_nan_window_matches_matlab(helper_rate_ref):
    ref = helper_rate_ref
    stream = ref["stream"].ravel()
    onset, offset = ref["onset_nan"].ravel(), ref["offset_nan"].ravel()
    rate = stream2rate(stream, onset, offset)
    np.testing.assert_allclose(rate, ref["rate_stream_nan"].ravel(), rtol=1e-10, atol=1e-10, equal_nan=True)


def test_stream2rate_out_of_bounds_matches_matlab(helper_rate_ref):
    ref = helper_rate_ref
    stream = ref["stream"].ravel()
    onset, offset = ref["onset_oob"].ravel(), ref["offset_oob"].ravel()
    rate = stream2rate(stream, onset, offset)
    np.testing.assert_allclose(rate, ref["rate_stream_oob"].ravel(), rtol=1e-10, atol=1e-10, equal_nan=True)


def test_conv2rate_matches_matlab(helper_rate_ref):
    ref = helper_rate_ref
    ts = ref["ts"].ravel()
    stream = ref["stream"].ravel()

    for onset_key, offset_key, ref_ts_key, ref_stream_key in [
        ("onset1", "offset1", "rate_conv_ts_single", "rate_conv_stream_single"),
        ("onset5", "offset5", "rate_conv_ts_multi", "rate_conv_stream_multi"),
    ]:
        onset, offset = ref[onset_key].ravel(), ref[offset_key].ravel()
        np.testing.assert_allclose(
            conv2rate("timestamp", ts, onset, offset), ref[ref_ts_key].ravel(), rtol=1e-10, atol=1e-10
        )
        np.testing.assert_allclose(
            conv2rate("stream", stream, onset, offset), ref[ref_stream_key].ravel(), rtol=1e-10, atol=1e-10
        )

    with pytest.raises(ValueError):
        conv2rate("bogus", ts, ref["onset1"].ravel(), ref["offset1"].ravel())


@pytest.fixture(scope="module")
def helper_plotrange_ref():
    return loadmat(FIXDIR / "ref_helper_plotrange.mat")


def _psth_for_plotrange(ref, grp_key):
    stream2 = ref["stream2"].ravel()
    trigger2 = ref["trigger2"].ravel()
    grp = ref[grp_key].ravel()
    x, rate_rsp, _array_rsp, _base_rate = compute_rate("stream", stream2, trigger2, -300, 300)
    return compute_avggrp(x, rate_rsp, grp)


def test_get_plot_range_single_group_matches_matlab(helper_plotrange_ref):
    ref = helper_plotrange_ref
    psth = _psth_for_plotrange(ref, "grp_single")
    xl, yl = get_plot_range(psth)
    np.testing.assert_allclose(xl, ref["xl_single"].ravel(), rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(yl, ref["yl_single"].ravel(), rtol=1e-6, atol=1e-8)


def test_get_plot_range_multi_group_matches_matlab(helper_plotrange_ref):
    ref = helper_plotrange_ref
    psth = _psth_for_plotrange(ref, "grp_multi")
    xl, yl = get_plot_range(psth)
    np.testing.assert_allclose(xl, ref["xl_multi"].ravel(), rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(yl, ref["yl_multi"].ravel(), rtol=1e-6, atol=1e-8)


@pytest.fixture(scope="module")
def helper_events_ref():
    return loadmat(FIXDIR / "ref_helper_events.mat")


def test_compute_events_on_psth_single_event_matches_matlab(helper_events_ref):
    ref = helper_events_ref
    trigger, grp = ref["trigger3"].ravel(), ref["grp3"].ravel()
    events = ref["event_single"].ravel()

    med_events, skip_events = compute_events_on_psth(events, trigger, grp, ["EvA"])
    ref_med = ref["med_single"]  # [nGroup, nEvent]
    for row, g in enumerate(sorted(med_events)):
        np.testing.assert_allclose(med_events[g], ref_med[row], rtol=1e-8, atol=1e-10)
    np.testing.assert_array_equal(skip_events, ref["skip_single"].ravel().astype(bool))


def test_compute_events_on_psth_multi_event_matches_matlab(helper_events_ref):
    ref = helper_events_ref
    trigger, grp = ref["trigger3"].ravel(), ref["grp3"].ravel()
    events = ref["event_multi"]

    med_events, skip_events = compute_events_on_psth(events, trigger, grp, ["EvA", "EvB"])
    ref_med = ref["med_multi"]  # [nGroup, nEvent]
    for row, g in enumerate(sorted(med_events)):
        np.testing.assert_allclose(med_events[g], ref_med[row], rtol=1e-8, atol=1e-10)
    np.testing.assert_array_equal(skip_events, ref["skip_multi"].ravel().astype(bool))


def test_compute_events_on_psth_skip_flag_matches_matlab(helper_events_ref):
    """An event column identical to trigger (aligned==0 for every trial)
    should be flagged to skip drawing."""
    ref = helper_events_ref
    trigger, grp = ref["trigger3"].ravel(), ref["grp3"].ravel()
    events = ref["event_zero"].ravel()

    med_events, skip_events = compute_events_on_psth(events, trigger, grp, ["EvZero"])
    ref_med = ref["med_zero"]
    for row, g in enumerate(sorted(med_events)):
        np.testing.assert_allclose(med_events[g], ref_med[row], rtol=1e-8, atol=1e-10)
    np.testing.assert_array_equal(skip_events, ref["skip_zero"].ravel().astype(bool))


# --- large-scale, realistic-magnitude ms timestamps -------------------------
# Every timing input in this codebase (trigger/trial_start/trial_end/onset/
# offset) is documented (see each .m file's `help` text) as milliseconds from
# session start. The tests above use a synthetic few-second session, which
# never exercises timestamps/indices in the range real sessions actually use
# (the demo's own sample_session.mat runs to ~2.4e6 ms). This matters
# concretely for stream2rate.m, whose help text says it uses onset/offset
# *directly as 1-based array indices* into the stream -- a bug that only
# manifests with indices in the hundreds of thousands wouldn't be caught by
# a 3-second fixture. This batch uses a 200,000 ms (200 s) synthetic session
# with triggers/windows in the 10^4-10^5 range to close that gap.


@pytest.fixture(scope="module")
def helper_rate_largescale_ref():
    return loadmat(FIXDIR / "ref_helper_rate_largescale.mat")


def test_train2array_varwin_large_scale_matches_matlab(helper_rate_largescale_ref):
    ref = helper_rate_largescale_ref
    stream = ref["stream_big"].ravel()
    trigger = ref["trigger_big"].ravel()  # e.g. [30000, 80000, 130000, 170000, 190000]
    trial_start, trial_end = float(ref["trial_start"].item()), float(ref["trial_end"].item())
    ar, t_time = train2array_varwin(stream, trigger, trial_start, trial_end)
    np.testing.assert_allclose(t_time, ref["tVarwin_big"].ravel())
    np.testing.assert_allclose(ar, ref["arVarwin_big"], rtol=1e-10, atol=1e-10, equal_nan=True)


def test_train2array_fixwin_large_scale_matches_matlab(helper_rate_largescale_ref):
    ref = helper_rate_largescale_ref
    stream = ref["stream_big"].ravel()
    trigger = ref["trigger_big"].ravel()
    trial_start, trial_end = float(ref["trial_start"].item()), float(ref["trial_end"].item())
    ar, t_time = train2array_fixwin(stream, trigger, (trial_start, trial_end))
    np.testing.assert_allclose(t_time, ref["tFixwin_big"].ravel())
    np.testing.assert_allclose(ar, ref["arFixwin_big"], rtol=1e-10, atol=1e-10, equal_nan=True)


def test_ts2array_large_scale_matches_matlab(helper_rate_largescale_ref):
    ref = helper_rate_largescale_ref
    ts = ref["ts_big"].ravel()  # 500 candidate spikes drawn from randi([1 200000])
    trigger = ref["trigger_big"].ravel()
    trial_start, trial_end = float(ref["trial_start"].item()), float(ref["trial_end"].item())
    win_len = int(ref["win_len"].item())
    x, array_rsp, n_resp = ts2array(ts, trigger, trial_start - win_len, trial_end + win_len)
    np.testing.assert_allclose(x, ref["x_ts2arr_big"].ravel())
    np.testing.assert_allclose(array_rsp, ref["arr_ts2arr_big"], rtol=1e-10, atol=1e-10, equal_nan=True)
    np.testing.assert_allclose(n_resp, ref["n_resp_big"].ravel())


def test_compute_rate_stream_large_scale_matches_matlab(helper_rate_largescale_ref):
    ref = helper_rate_largescale_ref
    stream = ref["stream_big"].ravel()
    trigger = ref["trigger_big"].ravel()
    trial_start, trial_end = float(ref["trial_start"].item()), float(ref["trial_end"].item())
    x, rate_rsp, array_rsp, _base_rate = compute_rate("stream", stream, trigger, trial_start, trial_end)
    np.testing.assert_allclose(x, ref["x_stream_big"].ravel())
    np.testing.assert_allclose(rate_rsp, ref["rate_stream_big"], rtol=1e-10, atol=1e-10, equal_nan=True)


def test_compute_rate_timestamp_large_scale_matches_matlab(helper_rate_largescale_ref):
    ref = helper_rate_largescale_ref
    ts = ref["ts_big"].ravel()
    trigger = ref["trigger_big"].ravel()
    trial_start, trial_end = float(ref["trial_start"].item()), float(ref["trial_end"].item())
    win_len = int(ref["win_len"].item())
    x, rate_rsp, array_rsp, _base_rate = compute_rate("timestamp", ts, trigger, trial_start, trial_end, win_len=win_len)
    np.testing.assert_allclose(x, ref["x_ts_big"].ravel())
    np.testing.assert_allclose(rate_rsp, ref["rate_ts_big"], rtol=1e-8, atol=1e-8, equal_nan=True)


def test_compute_avggrp_large_scale_matches_matlab(helper_rate_largescale_ref):
    ref = helper_rate_largescale_ref
    x = ref["x_stream_big"].ravel()
    rate_rsp = ref["rate_stream_big"]
    grp = ref["grp_big"].ravel()
    psth = compute_avggrp(x, rate_rsp, grp)
    np.testing.assert_allclose(psth.mean, ref["mean_big"], rtol=1e-8, atol=1e-8, equal_nan=True)
    np.testing.assert_allclose(psth.grpid, ref["grpid_big"].ravel())
    np.testing.assert_allclose(psth.idx_sorted_by_num, ref["idx_sorted_by_num_big"].ravel())


def test_get_plot_range_large_scale_matches_matlab(helper_rate_largescale_ref):
    ref = helper_rate_largescale_ref
    x = ref["x_stream_big"].ravel()
    rate_rsp = ref["rate_stream_big"]
    grp = ref["grp_big"].ravel()
    psth = compute_avggrp(x, rate_rsp, grp)
    xl, yl = get_plot_range(psth)
    np.testing.assert_allclose(xl, ref["xl_big"].ravel(), rtol=1e-6, atol=1e-8)
    np.testing.assert_allclose(yl, ref["yl_big"].ravel(), rtol=1e-6, atol=1e-8)


def test_ts2rate_large_scale_matches_matlab(helper_rate_largescale_ref):
    ref = helper_rate_largescale_ref
    ts = ref["ts_big"].ravel()

    onset1, offset1 = ref["onset_big1"].ravel(), ref["offset_big1"].ravel()  # 60000, 65000
    np.testing.assert_allclose(ts2rate(ts, onset1, offset1), ref["rate_ts_big_single"].ravel(), rtol=1e-10, atol=1e-10)

    onset5, offset5 = ref["onset_big5"].ravel(), ref["offset_big5"].ravel()  # 5 windows, 10^4-2*10^5 range
    np.testing.assert_allclose(ts2rate(ts, onset5, offset5), ref["rate_ts_big_multi"].ravel(), rtol=1e-10, atol=1e-10)


def test_stream2rate_large_scale_matches_matlab(helper_rate_largescale_ref):
    ref = helper_rate_largescale_ref
    stream = ref["stream_big"].ravel()

    onset1, offset1 = ref["onset_big1"].ravel(), ref["offset_big1"].ravel()
    np.testing.assert_allclose(
        stream2rate(stream, onset1, offset1), ref["rate_stream_big_single"].ravel(), rtol=1e-10, atol=1e-10
    )

    onset5, offset5 = ref["onset_big5"].ravel(), ref["offset_big5"].ravel()
    np.testing.assert_allclose(
        stream2rate(stream, onset5, offset5), ref["rate_stream_big_multi"].ravel(), rtol=1e-10, atol=1e-10
    )


def test_stream2rate_large_scale_out_of_bounds_matches_matlab(helper_rate_largescale_ref):
    """offset_big_oob = [100010, 205000] against a 200,000-sample stream --
    the second window's offset exceeds the stream length by 5000 samples."""
    ref = helper_rate_largescale_ref
    stream = ref["stream_big"].ravel()
    onset, offset = ref["onset_big_oob"].ravel(), ref["offset_big_oob"].ravel()
    rate = stream2rate(stream, onset, offset)
    np.testing.assert_allclose(rate, ref["rate_stream_big_oob"].ravel(), rtol=1e-10, atol=1e-10, equal_nan=True)
    assert np.isnan(rate[1])


def test_stream2rate_tiny_window_boundary_inclusive_matches_matlab(helper_rate_largescale_ref):
    """stream2rate.m's help text: 'it takes onset <= time <= offset (not
    onset <= time < offset). This is important when window is small.'
    Windows here are a 3-sample window, a *1-sample* window (onset==offset),
    and a window touching the stream's final sample -- all at large
    (10^5-scale) indices so both the boundary-inclusivity AND large-index
    behavior are covered together. Cross-checked against a manually
    computed expected value, not just MATLAB's output."""
    ref = helper_rate_largescale_ref
    stream = ref["stream_big"].ravel()
    onset, offset = ref["onset_tiny"].ravel(), ref["offset_tiny"].ravel()

    rate = stream2rate(stream, onset, offset)
    np.testing.assert_allclose(rate, ref["rate_stream_tiny"].ravel(), rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(rate, ref["expected_tiny"].ravel(), rtol=1e-12, atol=1e-12)

    # onset[1] == offset[1] == 100000 (1-sample window): rate should be
    # exactly that single sample, not NaN and not an average of neighbors.
    np.testing.assert_allclose(rate[1], stream[100000 - 1], rtol=1e-12, atol=1e-12)


def test_conv2rate_large_scale_matches_matlab(helper_rate_largescale_ref):
    ref = helper_rate_largescale_ref
    ts = ref["ts_big"].ravel()
    stream = ref["stream_big"].ravel()
    onset1, offset1 = ref["onset_big1"].ravel(), ref["offset_big1"].ravel()

    np.testing.assert_allclose(
        conv2rate("timestamp", ts, onset1, offset1), ref["rate_conv_ts_big_single"].ravel(), rtol=1e-10, atol=1e-10
    )
    np.testing.assert_allclose(
        conv2rate("stream", stream, onset1, offset1),
        ref["rate_conv_stream_big_single"].ravel(),
        rtol=1e-10,
        atol=1e-10,
    )


def test_compute_events_on_psth_large_scale_matches_matlab(helper_rate_largescale_ref):
    ref = helper_rate_largescale_ref
    trigger = ref["trigger_big"].ravel()  # 10^4-10^5 range
    grp = ref["grp_big"].ravel()
    events = ref["event_single_big"].ravel()

    med_events, skip_events = compute_events_on_psth(events, trigger, grp, ["EvA"])
    ref_med = ref["med_single_big"]
    for row, g in enumerate(sorted(med_events)):
        np.testing.assert_allclose(med_events[g], ref_med[row], rtol=1e-8, atol=1e-10)
    np.testing.assert_array_equal(skip_events, ref["skip_single_big"].ravel().astype(bool))
