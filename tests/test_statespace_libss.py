# Validates the previously-unvalidated libss round (psth2ss,
# analyze_state_space_orig, analyze_state_space_tnc) against real MATLAB,
# run via the MATLAB MCP tool against libss/demo_analyse_state_space.m's
# own real workflow -- Motion Parallax fixation psths from
# Y:\NeuRLab\Analysis\, the first real caller found for any of these
# functions (see CLAUDE.md's libss Scope entry for the caller search that
# came up empty everywhere else). Gated behind a data-availability skip,
# same pattern as tests/test_bigtable.py's requires_demo_data, in case
# this network path isn't reachable in some environment.
from pathlib import Path

import numpy as np
import pytest

from libtimeseries.plot_timecourse import plot_neuron_psths
from libtimeseries.psth_io import dict_to_psth, load_psth_fpaths
from libtimeseries.statespace import analyze_state_space_orig, analyze_state_space_tnc, cluster_psths, psth2ss

DATA_ROOT = Path(r"Y:\NeuRLab\Analysis")
SUBJECTS = [100001, 100002]
FNAME = "MotionParallaxFix_t0_psth_phase0_w80.mat"

requires_motion_parallax_data = pytest.mark.skipif(
    not all((DATA_ROOT / str(s) / FNAME).exists() for s in SUBJECTS),
    reason=f"Motion Parallax fixture data not found under {DATA_ROOT}",
)

PROBE_RECORDING_FPATH = Path(r"Z:\km_lab\libkm\libtimeseries\probe_recording_sample.mat")

requires_probe_recording_data = pytest.mark.skipif(
    not PROBE_RECORDING_FPATH.exists(),
    reason=f"probe_recording_sample.mat not found at {PROBE_RECORDING_FPATH}",
)


@pytest.fixture(scope="module")
def mp0_phase0_state_space():
    """Reproduces demo_analyse_state_space.m's data-loading + filtering
    for cPSTH{1,1} (mp_type=0, phase=0) -- load_psth_files.m itself is
    lab-network path-resolution infrastructure (out of scope, see
    CLAUDE.md), so this loads the same 2 raw files directly via
    load_psth_fpaths, then replicates the demo's own 2-line filter
    (filter_psth_by_n(dt,'n_grp',10) + the ginfo.unq_grp equality check)
    inline rather than porting filter_psth_by_n.m for this alone."""
    fpaths = [str(DATA_ROOT / str(s) / FNAME) for s in SUBJECTS]
    raw = load_psth_fpaths(fpaths)
    psths = {name: dict_to_psth(d) for name, d in raw.items()}

    expected_unq_grp = np.array([-9999] + list(np.arange(-2, 2.001, 0.5)))
    kept = {}
    for name, p in psths.items():
        if p.mean.shape[0] < 10:
            continue
        if p.ginfo is None or not np.allclose(np.sort(p.ginfo.get("unq_grp", [])), np.sort(expected_unq_grp)):
            continue
        kept[name] = p

    ss_rsp, rsp_tcn, names = psth2ss(kept)
    return ss_rsp, rsp_tcn, names


@requires_motion_parallax_data
def test_psth2ss_matches_matlab(mp0_phase0_state_space):
    ss_rsp, rsp_tcn, names = mp0_phase0_state_space
    assert ss_rsp.shape == (4840, 115)
    assert rsp_tcn.shape == (484, 10, 115)
    assert len(names) == 115
    np.testing.assert_allclose(ss_rsp[:3, :3], np.full((3, 3), [10.0, 0.0, 0.0]))
    np.testing.assert_allclose(rsp_tcn[0, 0, :3], [10.0, 0.0, 0.0])
    assert ss_rsp.sum() == pytest.approx(6697773.958333, abs=1e-2)
    assert ss_rsp.mean() == pytest.approx(12.033370, abs=1e-5)


@requires_motion_parallax_data
def test_analyze_state_space_orig_matches_matlab(mp0_phase0_state_space):
    _ss_rsp, rsp_tcn, _names = mp0_phase0_state_space
    res = analyze_state_space_orig(rsp_tcn)
    assert res.ss_rsp.shape == (4840, 115)
    expected = np.array(
        [
            [0.0498, -0.6985, -0.6513],
            [0.0498, -0.6985, -0.6513],
            [0.0498, -0.6985, -0.6513],
        ]
    )
    np.testing.assert_allclose(res.ss_rsp[:3, :3], expected, atol=1e-4)
    assert res.ss_rsp.sum() == pytest.approx(0.0, abs=1e-6)
    assert res.ss_rsp.mean() == pytest.approx(0.0, abs=1e-10)


@requires_motion_parallax_data
def test_analyze_state_space_tnc_matches_matlab(mp0_phase0_state_space):
    """Regression guard for the real bug found this round: an earlier
    thin-wrapper version of analyze_state_space_tnc (delegating to
    analyze_state_space after a TNC->TCN permute) got pca_explained right
    but rdm/pairwise_dist wrong, because analyze_state_space_TNC.m
    computes those two from the RAW input, not the z-scored one -- see
    analyze_state_space_tnc's own docstring."""
    _ss_rsp, rsp_tcn, _names = mp0_phase0_state_space
    rsp_tnc = rsp_tcn.transpose(0, 2, 1)
    res = analyze_state_space_tnc(rsp_tnc)

    np.testing.assert_allclose(
        res.pca_explained[:5], [40.9781, 8.4601, 5.6082, 3.9374, 3.3556], atol=1e-3
    )

    expected_rdm = np.array(
        [
            [0.0, 0.5224, 0.4876],
            [0.5224, 0.0, 0.1070],
            [0.4876, 0.1070, 0.0],
        ]
    )
    np.testing.assert_allclose(res.rdm[:3, :3], expected_rdm, atol=1e-4)

    np.testing.assert_allclose(
        res.pairwise_dist[0, :5], [92.3422, 110.8627, 100.7554, 115.1712, 95.5396], atol=1e-3
    )
    np.testing.assert_allclose(
        res.pairwise_dist[99, :5], [184.4207, 176.8000, 169.2657, 182.3086, 171.1037], atol=1e-3
    )


@pytest.fixture(scope="module")
def probe_recording_neuron_psths():
    """Reproduces demo_analyse_state_space.m's real final cell:
    probe_recording_sample.mat (10 real units, 207 trials) through
    plot_neuron_psths. Real MATLAB's own call for this exact data used to
    crash (a genuine nanstd/compute_avggrp.m size-mismatch bug) -- fixed
    by the user in the real MATLAB source, then re-validated here."""
    from scipy.io import loadmat

    d = loadmat(str(PROBE_RECORDING_FPATH), squeeze_me=True)
    c_spikes = [np.atleast_1d(np.asarray(u, dtype=float)).ravel() for u in d["cSpikes"]]
    trial_start = np.asarray(d["trial_start"], dtype=float).ravel()
    rew_on = np.asarray(d["rew_on"], dtype=float).ravel()

    axes, avg_psths, pop_psths = plot_neuron_psths(
        "timestamp", c_spikes, trial_start, -2000, 10000, None,
        n_row=2, n_col=3, event=rew_on, event_header=["RewOn"],
    )
    return avg_psths, pop_psths


@requires_probe_recording_data
def test_plot_neuron_psths_matches_matlab(probe_recording_neuron_psths):
    avg_psths, pop_psths = probe_recording_neuron_psths
    assert avg_psths.rate_rsp.shape == (10, 1201)
    assert len(pop_psths) == 10

    expected = np.array(
        [
            [1.76328502, 1.78743961, 1.73913043, 1.78743961, 1.76328502],
            [12.02898551, 12.51207729, 12.60869565, 12.53623188, 12.58454106],
        ]
    )
    np.testing.assert_allclose(avg_psths.rate_rsp[:2, :5], expected, atol=1e-6)
    assert np.nansum(avg_psths.rate_rsp) == pytest.approx(150112.077295, abs=1e-2)


@requires_probe_recording_data
def test_cluster_psths_matches_matlab_clustering(probe_recording_neuron_psths):
    """Real MATLAB's cid_kmeans = [1 3 1 1 3 3 1 1 2 3] (1-based, arbitrary
    label numbering per k-means run) -- compared here by grouping
    (which units end up in the same cluster), not by exact label value,
    since cluster-id numbering is inherently arbitrary/seed-dependent."""
    avg_psths, _pop_psths = probe_recording_neuron_psths
    result = cluster_psths(avg_psths.rate_rsp, test_diff=0)
    assert result.cid_kmeans.shape == (10,)

    matlab_labels = np.array([1, 3, 1, 1, 3, 3, 1, 1, 2, 3])

    def grouping(labels):
        return {frozenset(np.flatnonzero(labels == lab)) for lab in np.unique(labels)}

    assert grouping(result.cid_kmeans) == grouping(matlab_labels)


@requires_probe_recording_data
def test_psth2ss_pop_psths_matches_matlab(probe_recording_neuron_psths):
    """Covers the real script's own final line, corrected to
    psth2ss(pop_psths) instead of psth2ss(avg_psths) -- see
    main_probe_recording's docstring in libss/demo_analyse_state_space.py."""
    _avg_psths, pop_psths = probe_recording_neuron_psths
    ss_rsp, rsp_tcn, names = psth2ss(pop_psths)
    assert ss_rsp.shape == (1201, 10)
    assert rsp_tcn.shape == (1201, 1, 10)
    assert len(names) == 10
