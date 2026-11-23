"""Tests for libtimeseries/psth_io.py (asave_psth.m / load_psth_fpaths.m port).

Cross-language interop (Python-saved file loads correctly in real MATLAB,
and vice versa) was verified manually this session via the MATLAB MCP tool
-- see the plan/session notes -- since a live MATLAB engine isn't wired
into the automated test suite. What's automated here:
  - a pure-Python round trip (no MATLAB involved)
  - loading `ref_psth_saved_by_matlab.mat`, a fixture saved by the real
    `asave_psth.m` (tests/fixtures/ref_psth_saved_by_matlab.mat), which is
    the half of the interop story that *can* run without a live MATLAB
  - append semantics, save_raw, unitname validation, and the defensive
    compressed-integrity-check retry
"""
from pathlib import Path

import numpy as np
import pytest

from libtimeseries.avggrp import compute_avggrp
from libtimeseries.psth_io import (
    dict_to_psth,
    load_psth,
    load_psth_fpaths,
    psth_to_dict,
    save_psth,
)
from libtimeseries.rate import compute_rate

FIXDIR = Path(__file__).parent.parent / "fixtures"


def _make_psth(seed=0, grp=(1.0, 2.0, 1.0, 2.0, 1.0)):
    rng = np.random.default_rng(seed)
    stream = rng.standard_normal(5000)
    trigger = np.array([500.0, 1200.0, 2100.0, 3300.0, 4200.0])
    x, rate_rsp, array_rsp, _base_rate = compute_rate("stream", stream, trigger, -300, 300)
    psth = compute_avggrp(x, rate_rsp, np.array(grp))
    psth.array_rsp = array_rsp
    return psth


def test_python_only_round_trip(tmp_path):
    psth = _make_psth()
    fpath = tmp_path / "m1s2r3.mat"

    save_psth(fpath, psth, "m1s2r3", save_raw=True)
    loaded = load_psth(fpath)
    assert list(loaded.keys()) == ["m1s2r3"]

    psth2 = dict_to_psth(loaded["m1s2r3"])
    np.testing.assert_allclose(psth2.x, psth.x)
    np.testing.assert_allclose(psth2.mean, psth.mean, equal_nan=True)
    np.testing.assert_allclose(psth2.sem, psth.sem, equal_nan=True)
    np.testing.assert_allclose(psth2.std, psth.std, equal_nan=True)
    np.testing.assert_allclose(psth2.numel, psth.numel, equal_nan=True)
    np.testing.assert_allclose(psth2.grpid, psth.grpid)
    np.testing.assert_allclose(psth2.gname, psth.gname)
    np.testing.assert_allclose(psth2.gnumel, psth.gnumel)
    np.testing.assert_allclose(psth2.n_grp, psth.n_grp)
    np.testing.assert_allclose(psth2.idx_sorted_by_num, psth.idx_sorted_by_num)
    np.testing.assert_allclose(psth2.rate_rsp, psth.rate_rsp, equal_nan=True)
    # array_rsp is always dropped by asave_psth.m's design, even with save_raw
    assert psth2.array_rsp is None


def test_save_raw_false_drops_rate_rsp(tmp_path):
    psth = _make_psth()
    fpath = tmp_path / "m1s2r3.mat"
    save_psth(fpath, psth, "m1s2r3", save_raw=False)

    loaded = dict_to_psth(load_psth(fpath)["m1s2r3"])
    assert loaded.rate_rsp.size == 0
    # non-raw fields should still be intact
    np.testing.assert_allclose(loaded.mean, psth.mean, equal_nan=True)


def test_save_psth_always_drops_array_rsp(tmp_path):
    psth = _make_psth()
    assert psth.array_rsp is not None  # sanity: we did populate it
    fpath = tmp_path / "m1s2r3.mat"
    save_psth(fpath, psth, "m1s2r3", save_raw=True)
    loaded = dict_to_psth(load_psth(fpath)["m1s2r3"])
    assert loaded.array_rsp is None


def test_append_preserves_existing_variable(tmp_path):
    fpath = tmp_path / "shared.mat"
    psth_a = _make_psth(seed=0)
    psth_b = _make_psth(seed=1, grp=(1.0, 1.0, 2.0, 2.0, 1.0))

    save_psth(fpath, psth_a, "m1s2r3")
    save_psth(fpath, psth_b, "m4s5r6")

    loaded = load_psth(fpath)
    assert set(loaded.keys()) == {"m1s2r3", "m4s5r6"}
    np.testing.assert_allclose(dict_to_psth(loaded["m1s2r3"]).mean, psth_a.mean, equal_nan=True)
    np.testing.assert_allclose(dict_to_psth(loaded["m4s5r6"]).mean, psth_b.mean, equal_nan=True)


def test_save_uses_compression(tmp_path, monkeypatch):
    """Regression test: MATLAB's default save() compresses (confirmed
    empirically against a real lab .mat file -- re-saving it uncompressed
    nearly doubled its size, from 1.42MB to 2.5MB). save_psth must pass
    do_compression=True to savemat, or every read-modify-write append
    silently bloats the file -- ironically reproducing, via a different
    mechanism, the same file-growth problem the read-modify-write design
    exists to avoid. Checked directly (not via a file-size heuristic, which
    is fragile: struct overhead from the many non-payload fields dominates
    at small test-fixture sizes and would mask a regression).
    """
    import libtimeseries.psth_io as psth_io

    captured = {}
    real_savemat = psth_io.savemat

    def spy_savemat(*args, **kwargs):
        captured.update(kwargs)
        return real_savemat(*args, **kwargs)

    monkeypatch.setattr(psth_io, "savemat", spy_savemat)

    psth = _make_psth()
    save_psth(tmp_path / "m1s2r3.mat", psth, "m1s2r3")

    assert captured.get("do_compression") is True


def test_append_overwrites_same_name(tmp_path):
    fpath = tmp_path / "shared.mat"
    psth_a = _make_psth(seed=0)
    psth_b = _make_psth(seed=1, grp=(1.0, 1.0, 2.0, 2.0, 1.0))

    save_psth(fpath, psth_a, "m1s2r3")
    save_psth(fpath, psth_b, "m1s2r3")  # same name, different data

    loaded = load_psth(fpath)
    assert list(loaded.keys()) == ["m1s2r3"]
    np.testing.assert_allclose(dict_to_psth(loaded["m1s2r3"]).mean, psth_b.mean, equal_nan=True)


@pytest.mark.parametrize(
    "name",
    ["m1s2r3", "m12s34r5", "m1s2r3e4u5", "m1c2r3", "m1c2"],
)
def test_valid_unitnames_accepted(tmp_path, name):
    psth = _make_psth()
    save_psth(tmp_path / "f.mat", psth, name)  # should not raise


@pytest.mark.parametrize("name", ["not_a_valid_name", "session1", "unit_42", ""])
def test_invalid_unitnames_rejected(tmp_path, name):
    psth = _make_psth()
    with pytest.raises(ValueError, match="unitname is not right"):
        save_psth(tmp_path / "f.mat", psth, name)


def test_load_psth_fpaths_combines_and_warns_on_redundant(tmp_path):
    psth_a = _make_psth(seed=0)
    psth_b = _make_psth(seed=1, grp=(1.0, 1.0, 2.0, 2.0, 1.0))

    f1 = tmp_path / "f1.mat"
    f2 = tmp_path / "f2.mat"
    save_psth(f1, psth_a, "m1s2r3")
    save_psth(f2, psth_b, "m4s5r6")
    # redundant name across files
    save_psth(f2, psth_a, "m1s2r3")

    with pytest.warns(UserWarning, match="Redundant psth"):
        combined = load_psth_fpaths([f1, f2])
    assert set(combined.keys()) == {"m1s2r3", "m4s5r6"}


def test_load_psth_fpaths_skips_missing_files(tmp_path):
    psth = _make_psth()
    f1 = tmp_path / "f1.mat"
    save_psth(f1, psth, "m1s2r3")
    missing = tmp_path / "does_not_exist.mat"

    combined = load_psth_fpaths([f1, missing])
    assert list(combined.keys()) == ["m1s2r3"]


def test_load_psth_retries_on_integrity_check_failure(tmp_path, monkeypatch):
    """Simulates scipy's strict compressed-length check rejecting a file
    MATLAB itself would still open -- the exact failure mode described by
    the user for their existing large/repeatedly-appended .mat files."""
    import libtimeseries.psth_io as psth_io

    psth = _make_psth()
    fpath = tmp_path / "m1s2r3.mat"
    save_psth(fpath, psth, "m1s2r3")

    real_loadmat = psth_io.loadmat
    call_count = {"n": 0}

    def flaky_loadmat(*args, **kwargs):
        call_count["n"] += 1
        if not kwargs.get("verify_compressed_data_integrity") is False:
            raise ValueError("Wrong length in compressed sequence")
        return real_loadmat(*args, **kwargs)

    monkeypatch.setattr(psth_io, "loadmat", flaky_loadmat)

    with pytest.warns(UserWarning, match="strict-mode load failed"):
        loaded = load_psth(fpath)
    assert "m1s2r3" in loaded
    assert call_count["n"] == 2  # first (strict) attempt failed, retry succeeded


def test_load_psth_reraises_unrelated_errors(tmp_path, monkeypatch):
    """An error unrelated to compressed-data-integrity should NOT trigger
    the relaxed-integrity retry -- that retry only helps with that one
    specific failure mode."""
    import libtimeseries.psth_io as psth_io

    def broken_loadmat(*args, **kwargs):
        raise ValueError("totally unrelated failure")

    monkeypatch.setattr(psth_io, "loadmat", broken_loadmat)

    with pytest.raises(ValueError, match="totally unrelated failure"):
        load_psth(tmp_path / "whatever.mat")


# --- fixture saved by the real asave_psth.m (MATLAB) -------------------
# Generated via: rng(4); stream = randn(1,5000); trigger = [500;1200;2100;
# 3300;4200]; grp = [1;2;1;2;1] for m10s20r1 (save_raw=1), grp2 =
# [1;1;2;2;1] for m10s20r2 (save_raw=0, same x/rate_rsp inputs).


@pytest.fixture(scope="module")
def matlab_saved_ref():
    return load_psth(FIXDIR / "ref_psth_saved_by_matlab.mat")


def test_load_psth_reads_matlab_saved_file(matlab_saved_ref):
    assert set(matlab_saved_ref.keys()) == {"m10s20r1", "m10s20r2"}


def test_matlab_saved_psth_save_raw_true(matlab_saved_ref):
    psth = dict_to_psth(matlab_saved_ref["m10s20r1"])
    np.testing.assert_allclose(psth.mean[0, :5], [0.1614, 0.4189, 0.0470, -0.9850, -0.9115], atol=1e-4)
    np.testing.assert_allclose(psth.mean[1, :5], [-0.3712, 0.3967, 0.5800, -0.4160, 0.1051], atol=1e-4)
    np.testing.assert_allclose(psth.grpid, [1, 2, 1, 2, 1])
    np.testing.assert_allclose(psth.gname, [1, 2])
    np.testing.assert_allclose(psth.idx_sorted_by_num, [2, 1])
    assert psth.rate_rsp.shape == (5, 61)  # save_raw=1 kept trial-to-trial data
    assert psth.array_rsp is None  # always dropped, even with save_raw=1


def test_matlab_saved_psth_save_raw_false(matlab_saved_ref):
    psth = dict_to_psth(matlab_saved_ref["m10s20r2"])
    np.testing.assert_allclose(psth.mean[0, :5], [0.0166, 0.0875, 0.5054, -1.6529, -0.6186], atol=1e-4)
    np.testing.assert_allclose(psth.grpid, [1, 1, 2, 2, 1])
    assert psth.rate_rsp.size == 0  # save_raw=0 (default) drops trial-to-trial data


def test_python_appends_to_matlab_saved_file(tmp_path, matlab_saved_ref):
    """The realistic mixed-language pattern: an existing file was created
    by MATLAB; Python appends a new psth to it without disturbing what's
    already there."""
    import shutil

    fpath = tmp_path / "shared_with_matlab.mat"
    shutil.copy(FIXDIR / "ref_psth_saved_by_matlab.mat", fpath)

    new_psth = _make_psth(seed=2)
    save_psth(fpath, new_psth, "m99s99r99")

    loaded = load_psth(fpath)
    assert set(loaded.keys()) == {"m10s20r1", "m10s20r2", "m99s99r99"}
    # the MATLAB-authored entries should be untouched
    np.testing.assert_allclose(dict_to_psth(loaded["m10s20r1"]).mean[0, :5], [0.1614, 0.4189, 0.0470, -0.9850, -0.9115], atol=1e-4)
    np.testing.assert_allclose(dict_to_psth(loaded["m99s99r99"]).mean, new_psth.mean, equal_nan=True)


def test_psth_to_dict_dict_to_psth_are_inverse(tmp_path):
    """Sanity check on the conversion helpers directly, without going
    through a file at all."""
    psth = _make_psth()
    d = psth_to_dict(psth)
    # array_rsp is preserved by psth_to_dict itself (save_psth is what
    # strips it, per asave_psth.m's design) -- round trip should match
    # every field compute_avggrp actually produces.
    psth2 = dict_to_psth(d)
    np.testing.assert_allclose(psth2.mean, psth.mean, equal_nan=True)
    np.testing.assert_allclose(psth2.array_rsp, psth.array_rsp, equal_nan=True)
