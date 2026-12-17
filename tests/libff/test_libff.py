"""libff port vs real MATLAB (ref_libff.mat, made by
validation/demo/matlab_scripts/make_ref_libff.m on libff's example_photometry_signal.mat)."""
from pathlib import Path

import numpy as np
import pytest
import scipy.io

from libff import get_photometry_baseline, get_photometry_baseline_simple, preprocess_photometry

EX = Path(r"Z:\km_lab\libkm\libff\example_photometry_signal.mat")
REF = Path(__file__).parents[1] / "fixtures" / "ref_libff.mat"
requires_example = pytest.mark.skipif(not EX.exists(), reason="example_photometry_signal.mat not reachable")


@pytest.fixture(scope="module")
def ref():
    return scipy.io.loadmat(REF, squeeze_me=True)


@pytest.fixture(scope="module")
def run(ref):
    if not EX.exists():
        pytest.skip("example data not reachable")
    d = scipy.io.loadmat(EX)
    return preprocess_photometry(d["rawG"], d["rawR"], return_internals=True)


@requires_example
def test_preprocess_photometry_matches_matlab(ref, run):
    o_g, internals = run
    idx = np.atleast_1d(ref["idx"]).astype(int) - 1
    np.testing.assert_allclose(internals["v_g"][idx], ref["vG_sub"], rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(internals["base_g"][idx], ref["baseG_sub"], rtol=1e-9, atol=1e-12, equal_nan=True)
    np.testing.assert_allclose(internals["b"], ref["b"], rtol=1e-6)
    np.testing.assert_allclose(o_g[:, idx], ref["oG_sub"], rtol=1e-6, atol=1e-8, equal_nan=True)


@requires_example
def test_baseline_simple_sparse_points(ref, run):
    _, internals = run
    _, fp = get_photometry_baseline_simple(internals["v_g"], 120000, 10)
    vi = np.flatnonzero(~np.isnan(fp)) + 1
    np.testing.assert_array_equal(vi, ref["fpG_valid_idx"])
    np.testing.assert_allclose(fp[vi - 1], ref["fpG_valid"], rtol=1e-12)


def test_get_photometry_baseline_matches_matlab(ref):
    raw = ref["gpb_raw"]
    sm, fp = get_photometry_baseline(raw, 60000, 10, trial_on=ref["gpb_on"], trial_off=ref["gpb_off"],
                                     unexp_rew_on=ref["gpb_unexp"], motor_time=np.arange(1, raw.size + 1))
    np.testing.assert_allclose(fp, ref["gpb_fp"], rtol=1e-12, equal_nan=True)
    np.testing.assert_allclose(sm, ref["gpb_sm"], rtol=1e-12, equal_nan=True)
