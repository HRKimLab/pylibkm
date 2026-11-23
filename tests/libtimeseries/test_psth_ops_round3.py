"""Tests for psth_ops.py round 3 (cat_tpsths, tb2tpsths, eval_psths) and
homogenize_psths' list / repack=False input.

`ref_cat_tpsths_demo.mat` was made in real MATLAB (read-only) from the demo
data in Z:\\km_lab\\libkm\\demo\\result:

    lick_RewOn = load_psth_files('lick_ab_RewOn.mat', MICE, 'analysis_root', [ROOT '\\']);
    loc_RewOn  = load_psth_files('loc_ab_RewOn.mat',  MICE, 'analysis_root', [ROOT '\\']);
    tp = 6x2 cell, rows = names, columns = {lick, loc}
    [conc, sConcBorder, sBorders] = cat_tpsths(tp, [], [], [], 'check_ginfo', 1);
    [conc_g, sCB_g, sB_g] = cat_tpsths(tp(4:6,:), [], [], [], 'x_by', 'grp');

`s`/`sg` hold [numel(x), nansum(mean), nansum(sem), x(end)] per output row
(NaN rows = rows MATLAB emptied because a psth had 4 groups, not the modal 3).
`x_by='grp'` on all 6 rows errors in MATLAB (mixed group counts), hence 4:6.
"""
import contextlib
import io
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

from libtimeseries.avggrp import compute_avggrp
from libtimeseries.population import homogenize_psths
from libtimeseries.psth_ops import cat_tpsths, combine_psths, eval_psths, tb2tpsths

DEMO_ROOT = Path(r"Z:\km_lab\libkm\demo\result")
FIX = Path(__file__).parent.parent / "fixtures" / "ref_cat_tpsths_demo.mat"
MICE = [159, 209, 210, 211, 213, 214, 215, 217, 218, 219]
requires_demo = pytest.mark.skipif(not DEMO_ROOT.is_dir(), reason="demo data not reachable")


def _summ(p):
    if p is None:
        return [np.nan] * 4
    return [p.x.size, np.nansum(p.mean), np.nansum(p.sem), p.x[-1]]


@pytest.fixture(scope="module")
def demo_tp():
    with contextlib.redirect_stdout(io.StringIO()), pytest.warns(UserWarning):
        lick, *_ = combine_psths("lick_ab_RewOn.mat", MICE, DEMO_ROOT)
        loc, *_ = combine_psths("loc_ab_RewOn.mat", MICE, DEMO_ROOT)
    m = loadmat(FIX, squeeze_me=True)
    names = [str(n) for n in m["names"]]
    return [[lick[n], loc[n]] for n in names], m


@requires_demo
def test_cat_tpsths_psth_mode_matches_matlab(demo_tp):
    tp, m = demo_tp
    with contextlib.redirect_stdout(io.StringIO()):
        conc, s_cb, s_b = cat_tpsths(tp, check_ginfo=True)
    np.testing.assert_allclose([_summ(p) for p in conc], m["s"], rtol=1e-9, equal_nan=True)
    np.testing.assert_allclose(s_cb, m["sConcBorder"], rtol=1e-12)
    np.testing.assert_allclose(s_b[1], m["sBorders"][1], rtol=1e-12)


@requires_demo
def test_cat_tpsths_grp_mode_matches_matlab(demo_tp):
    tp, m = demo_tp
    with contextlib.redirect_stdout(io.StringIO()):
        conc, s_cb, _ = cat_tpsths(tp[3:6], x_by="grp")
    np.testing.assert_allclose([_summ(p) for p in conc], m["sg"], rtol=1e-9, equal_nan=True)
    np.testing.assert_allclose(s_cb, m["sCB_g"], rtol=1e-12)


def _toy(seed, n_grp):
    rng = np.random.default_rng(seed)
    x = np.round(np.arange(-1, 1.0001, 0.01), 2)
    grp = np.repeat(np.arange(1, n_grp + 1), 10).astype(float)
    with contextlib.redirect_stdout(io.StringIO()):
        return compute_avggrp(x, rng.normal(size=(grp.size, x.size)), grp)


def test_homogenize_psths_list_repack_false_keeps_slots():
    ps = [_toy(0, 2), None, _toy(1, 3), _toy(2, 2)]
    with contextlib.redirect_stdout(io.StringIO()), pytest.warns(UserWarning):
        out, _, n_grp, flist, b_valid = homogenize_psths(ps, repack=False, check_ginfo=False)
    assert n_grp == 2 and flist == ["r1", "r2", "r3", "r4"]
    assert [p is None for p in out] == [False, True, True, False]
    assert list(b_valid) == [True, False, False, True]
    with contextlib.redirect_stdout(io.StringIO()), pytest.warns(UserWarning):
        packed, *_ = homogenize_psths(ps, check_ginfo=False)
    assert len(packed) == 2


def test_tb2tpsths_and_eval_psths():
    a, b = _toy(0, 2), _toy(1, 2)
    tb = [["VTA (left)", "DA"], ["m1s1r1", "%m1s2r1"], ["m1s3r1", "nope"]]
    tp, names, missing, cols = tb2tpsths(tb, {"m1s1r1": a, "m1s3r1": b})
    assert cols == ["VTA", "DA"] and missing == ["nope"]
    assert tp[0][0] is a and tp[0][1] is None and names[1][0] == "m1s3r1"

    a.event = {"TELEPORT_CD": np.array([1.0, 2.0])}

    def f(psth):
        psth.event["TELEPORT_CD"][1] = psth.event["TELEPORT_CD"][0]

    out = eval_psths({"a": a}, f)
    assert list(out["a"].event["TELEPORT_CD"]) == [1.0, 1.0]
    assert list(a.event["TELEPORT_CD"]) == [1.0, 2.0]  # input untouched
