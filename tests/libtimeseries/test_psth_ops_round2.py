"""MATLAB-parity tests for psth_ops.py round 2 (serialize_single_psth,
filter_psth_group, homogenize_psths_x, filter_psth_by_n).

Fixture `ref_psth_ops_round2.mat`, made in real MATLAB (Z:\\km_lab\\libkm,
read-only):

    rng(7); x = -2:0.01:3; grp2 = [ones(15,1); 2*ones(25,1); 3*ones(20,1)];
    pB = compute_avggrp(x, randn(60,numel(x)) + grp2*cos(x), grp2);
    pB.event = table([0.5;0.7;0.9],[1.5;1.6;2.8],'VariableNames',{'RewOn','Lick'});
    [ser, border] = serialize_single_psth(pB, [-1;-0.5;0], [1;1.5;2]);
    fmax/fmin/fbool = filter_psth_group(pB, 'argmax_gnumel'/'argmin_gnumel'/[1;0;1]);
    x2 = -1:0.01:4; pC = compute_avggrp(x2, randn(30,numel(x2)), repmat([1;2],15,1));
    st = struct('m1s1r1', pB, 'm1s2r1', pC);
    h_int = homogenize_psths_x(st, 'x_mode','intersect');
    h_man = homogenize_psths_x(st, 'x',[-1.5 2.5], 'x_mode','manual');
    filter_psth_by_n(st, 'n_grp', 2)

`homogenize_psths_x(..., 'x_mode','union')` errors in real MATLAB on this
input (see the function's docstring), so it has no reference.
"""
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

from libtimeseries.psth_io import _mat_struct_to_dict, dict_to_psth
from libtimeseries.psth_ops import (
    filter_psth_by_n,
    filter_psth_group,
    homogenize_psths_x,
    serialize_single_psth,
)

FIX = Path(__file__).parent.parent / "fixtures" / "ref_psth_ops_round2.mat"


@pytest.fixture(scope="module")
def ref():
    m = loadmat(FIX, struct_as_record=False, squeeze_me=True)
    d = {k: _mat_struct_to_dict(m[k]) for k in ("pB_noev", "pC", "r2", "h_int", "h_man")}
    pB = dict_to_psth(d["pB_noev"])
    pC = dict_to_psth(d["pC"])
    return pB, pC, d


def _eq(a, b, name):
    np.testing.assert_allclose(np.atleast_2d(np.asarray(a, dtype=float)),
                               np.atleast_2d(np.asarray(b, dtype=float)),
                               rtol=1e-10, atol=1e-12, equal_nan=True, err_msg=name)


def test_serialize_single_psth_matches_matlab(ref):
    pB, _, d = ref
    pB.event = {"RewOn": np.array([0.5, 0.7, 0.9]), "Lick": np.array([1.5, 1.6, 2.8])}
    out, border = serialize_single_psth(pB, np.array([-1, -0.5, 0]), np.array([1, 1.5, 2]))
    r = d["r2"]
    for f in ("x", "mean", "sem", "std", "numel", "pDiff", "n_grp"):
        _eq(getattr(out, f), r["ser"][f], f)
    _eq(border, r["ser_border"], "border")
    names = [str(s) for s in np.atleast_1d(r["ser_evname"])]
    got = [out.event[n][0] for n in names]
    _eq(got, r["ser_ev"], "events")


@pytest.mark.parametrize("key,arg", [("fmax", "argmax_gnumel"), ("fmin", "argmin_gnumel"),
                                     ("fbool", np.array([True, False, True]))])
def test_filter_psth_group_matches_matlab(ref, key, arg):
    pB, _, d = ref
    out = filter_psth_group(pB, arg)
    r = d["r2"][key]
    for f in ("mean", "sem", "std", "numel", "gname", "gnumel", "n_grp", "idx_sorted_by_num"):
        _eq(getattr(out, f), np.asarray(r[f]).reshape(np.shape(getattr(out, f))) if np.size(r[f]) else r[f], f)
    _eq(np.asarray(out.grp).reshape(-1), np.asarray(r["grp"]).reshape(-1), "grp")
    assert np.size(out.rate_rsp) == np.size(r["rate_rsp"])


@pytest.mark.parametrize("key,kw", [("h_int", dict(x_mode="intersect")),
                                    ("h_man", dict(x=[-1.5, 2.5], x_mode="manual"))])
def test_homogenize_psths_x_matches_matlab(ref, key, kw):
    pB, pC, d = ref
    out, b_valid = homogenize_psths_x({"m1s1r1": pB, "m1s2r1": pC}, **kw)
    assert b_valid.all()
    for name in ("m1s1r1", "m1s2r1"):
        for f in ("x", "mean", "sem", "numel"):
            _eq(getattr(out[name], f), d[key][name][f], f"{name}.{f}")


def test_homogenize_psths_x_union_errors_like_matlab(ref):
    pB, pC, _ = ref
    with pytest.raises(ValueError):
        homogenize_psths_x({"m1s1r1": pB, "m1s2r1": pC}, x_mode="union")


DEMO_ROOT = Path(r"Z:\km_lab\libkm\demo\result")


@pytest.mark.skipif(not DEMO_ROOT.is_dir(), reason="Z:\\km_lab\\libkm\\demo\\result not reachable")
def test_filter_psth_group_real_demo_data_matches_matlab():
    """Real caller: demo_population_analysis_framework.m line 159,
    `filter_psth_group(lick_RewOn, 'argmax_gnumel')`, with lick_RewOn from
    `load_psth_files('lick_ab_RewOn.mat', MICE, 'analysis_root', ...)`.
    The fixture holds MATLAB's per-psth [n groups, nansum(mean), nansum(sem),
    numel(grp)] for all 299 psths. Also checks that `combine_psths` loads the
    same 299 psths `load_psth_files` does."""
    import contextlib
    import io

    from libtimeseries.psth_ops import combine_psths

    mice = [159, 209, 210, 211, 213, 214, 215, 217, 218, 219]
    with contextlib.redirect_stdout(io.StringIO()), pytest.warns(UserWarning):
        comb, *_ = combine_psths("lick_ab_RewOn.mat", mice, DEMO_ROOT)
        ft = filter_psth_group(comb, "argmax_gnumel")
    m = loadmat(Path(__file__).parent.parent / "fixtures" / "ref_filter_psth_group_demo.mat", squeeze_me=True)
    names = [str(n) for n in m["names"]]
    assert sorted(names) == sorted(comb)
    for n, row in zip(names, m["s"]):
        p = ft[n]
        got = [np.atleast_2d(p.mean).shape[0], np.nansum(p.mean), np.nansum(p.sem), np.size(p.grp)]
        np.testing.assert_allclose(got, row, rtol=1e-9, err_msg=n)


def test_filter_psth_by_n_matches_matlab(ref):
    pB, pC, d = ref
    out = filter_psth_by_n({"m1s1r1": pB, "m1s2r1": pC}, n_grp=2)
    assert list(out) == [str(s) for s in np.atleast_1d(d["r2"]["fbyn_names"])]
