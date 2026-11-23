"""MATLAB-parity tests for libtimeseries/psth_ops.py.

Fixture `ref_psth_ops.mat` was made in real MATLAB (Z:\\km_lab\\libkm, read-only)
from a seeded synthetic psth:

    rng(5); x = -2:0.01:3; grp = repmat([1;2;3],20,1);
    rate_rsp = randn(60, numel(x)) + grp*sin(x);
    psth = compute_avggrp(x, rate_rsp, grp);

then every modify_psth op, realign_psth, nullify_psth and refine_psth was
applied to it (see the field names of `r` in the fixture for the exact
calls; triggers [0;0.1;0.2] with window [0 0.5] unless noted).
"""
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

from libtimeseries.psth_io import _mat_struct_to_dict, dict_to_psth
from libtimeseries.psth_ops import (
    array2array_fixwin,
    find_closest,
    modify_psth,
    nullify_psth,
    realign_psth,
    refine_psth,
    sample_trials_psth,
)

FIX = Path(__file__).parent.parent / "fixtures" / "ref_psth_ops.mat"
TR = np.array([0.0, 0.1, 0.2])


@pytest.fixture(scope="module")
def ref():
    m = loadmat(FIX, struct_as_record=False, squeeze_me=True)
    psth = dict_to_psth(_mat_struct_to_dict(m["psth"]))
    r = {k: _mat_struct_to_dict(getattr(m["r"], k)) for k in m["r"]._fieldnames}
    return psth, r


def _check(py, mat, fields=("x", "mean", "sem", "std", "numel")):
    for f in fields:
        np.testing.assert_allclose(
            np.atleast_2d(np.asarray(getattr(py, f), dtype=float)),
            np.atleast_2d(np.asarray(mat[f], dtype=float)),
            rtol=1e-10, atol=1e-12, equal_nan=True, err_msg=f,
        )


@pytest.mark.parametrize("op,trig,win,p1", [
    ("nullify", TR, [0, 0.5], None),
    ("trimright", 0, [0, 0], 0.5),
    ("cropleft", TR, [0, 0.5], None),
    ("homogenize", TR, [0, 0.5], 2),
    ("subtract_argmax_gnumel", 0, [0, 0], None),
    ("subtract_baseline", 0, [-1, 0], None),
    ("assignleft", TR, [0, 0.5], None),
    ("shift2right", TR, [0, 0.5], None),
    ("cumsum", 0, [0, 0], None),
])
def test_modify_psth_matches_matlab(ref, op, trig, win, p1):
    psth, r = ref
    out = modify_psth(psth, op, trig, win, p1)
    _check(out, r[op])
    np.testing.assert_allclose(out.rate_rsp, r[op]["rate_rsp"], equal_nan=True)


def test_modify_psth_adjust_x_matches_matlab(ref):
    psth, r = ref
    # exact-match ismember: use MATLAB's own x values to avoid fp drift
    out = modify_psth(psth, "adjust_x", 0, [0, 0], np.asarray(r["adjust_x"]["x"], dtype=float))
    _check(out, r["adjust_x"])


def test_modify_psth_subtract_mean_matches_matlab(ref):
    psth, r = ref
    out = modify_psth(psth, "subtract_mean")
    _check(out, r["subtract_mean"], fields=("x", "mean", "sem", "std"))


def test_modify_psth_cropright_not_ported(ref):
    psth, _ = ref
    with pytest.raises(NotImplementedError):
        modify_psth(psth, "cropright", TR, [0, 0.5])


def test_modify_psth_dict_and_unknown(ref):
    psth, r = ref
    out = modify_psth({"a": psth, "b": psth}, "cumsum")
    _check(out["b"], r["cumsum"])
    with pytest.raises(ValueError):
        modify_psth(psth, "argmin_gnumel")


def test_realign_psth_matches_matlab(ref):
    psth, r = ref
    out = realign_psth(psth, np.array([0.1, 0.25, 0.4]))
    _check(out, r["realign"], fields=("x", "mean", "sem", "std", "numel"))


def test_nullify_psth_matches_matlab(ref):
    psth, r = ref
    out = nullify_psth(psth, np.asarray(psth.x) < -1)
    _check(out, r["nullify_psth"], fields=("x", "mean", "sem", "std", "numel", "rate_rsp"))
    np.testing.assert_array_equal(out.gname, np.asarray(r["nullify_psth"]["gname"]).reshape(-1))


def test_refine_psth_matches_matlab(ref):
    _, r = ref
    p2 = dict_to_psth(r["refine_in"])
    out = refine_psth(p2, refine_group=True)
    _check(out, r["refine"])
    np.testing.assert_array_equal(np.asarray(out.gname).reshape(-1), np.asarray(r["refine"]["gname"]).reshape(-1))


def test_find_closest_and_fixwin():
    idx, b = find_closest([0.04, 10.0], np.arange(0, 1, 0.1), crit=0.5)
    assert idx[0] == 0 and b[0] and np.isnan(idx[1]) and not b[1]
    ar, t = array2array_fixwin(np.arange(10.0)[None, :], [3])
    # MATLAB places column tEvent (1-based 4) at 1-based column nLen-1 = 9
    assert ar[0, 8] == 3.0 and t.size == 21


def test_sample_trials_psth_draws_from_right_group(ref):
    psth, _ = ref
    rng = np.random.default_rng(0)
    x, rsp, grp = sample_trials_psth(psth, [5, 6, 7], (-1, 1), rng=rng)
    assert rsp.shape == (18, x.size) and np.all((x >= -1) & (x <= 1))
    assert list(grp) == [1] * 5 + [2] * 6 + [3] * 7
    rr = np.asarray(psth.rate_rsp)[:, (psth.x >= -1) & (psth.x <= 1)]
    g = np.asarray(psth.grp).reshape(-1)
    for row, gi in zip(rsp, grp):
        assert any(np.array_equal(row, cand) for cand in rr[g == gi])
