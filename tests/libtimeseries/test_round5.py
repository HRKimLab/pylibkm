"""MATLAB-parity tests for round 5: unitkey2str, grp_psth_structs,
plot_mpsth_xgrp, psths2array, psth2tuningfunc, remap_array.

`ref_grp_psth_structs_demo.mat` (real data, Z:\\km_lab\\libkm read-only):
    d = load_psth_files('lick_ab_RewOn.mat', MICE, 'analysis_root', [ROOT '\\']);  % 299 psths
    for each group type in {subject, session, sessiononly, run, unit}:
        [c, g] = grp_psth_structs(d, type);  % names, psths per group, member names

`ref_psths2array_tuning.mat` (synthetic):
    rng(5); x = -1:0.01:2; three psths m1s{1,2,3}r1 from compute_avggrp with
    3 groups, p.mean(2,5) = NaN;
    [A1,B1] = psths2array(P, 'mean', dn);  [A2,B2] = psths2array(P, 'sem', dn, 0.5, [-0.5 0.3]);
    rates = nanmean(p1.rate_rsp(:, p1.x>=0 & p1.x<0.5), 2)  (what psth2tuningfunc plots)
    rg = remap_array(p1.grp, [1 2 3], [0.1 1 10]);
"""
import contextlib
import io
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from scipy.io import loadmat  # noqa: E402

from libtimeseries.population import grp_psth_structs, plot_mpsth_xgrp, unitkey2str  # noqa: E402
from libtimeseries.psth2rate import psth2tuningfunc, psths2array  # noqa: E402
from libtimeseries.psth_io import _mat_struct_to_dict, dict_to_psth  # noqa: E402
from libutil.remap_array import remap_array  # noqa: E402

FIX = Path(__file__).parent.parent / "fixtures"
DEMO_ROOT = Path(r"Z:\km_lab\libkm\demo\result")
MICE = [159, 209, 210, 211, 213, 214, 215, 217, 218, 219]
requires_demo = pytest.mark.skipif(not DEMO_ROOT.is_dir(), reason="demo data not reachable")


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def test_unitkey2str():
    assert unitkey2str([[1, 2, 3, np.nan, np.nan]]) == ["m1s2r3"]
    assert unitkey2str([[1, 2, 3, 4, 5], [7, np.nan, np.nan, np.nan, 1]]) == ["m1s2r3e4u5", "m7sNaNrNaNeNaNu1"]
    assert unitkey2str([[1, 2, 4, 5]]) == ["m1s2r1e4u5"]
    assert unitkey2str([[1, 2]]) == ["m1s2"]


@pytest.fixture(scope="module")
def demo():
    from libtimeseries.psth_ops import combine_psths

    with contextlib.redirect_stdout(io.StringIO()), pytest.warns(UserWarning):
        d, *_ = combine_psths("lick_ab_RewOn.mat", MICE, DEMO_ROOT)
    return d, loadmat(FIX / "ref_grp_psth_structs_demo.mat", squeeze_me=True, struct_as_record=False)["G"]


@requires_demo
@pytest.mark.parametrize("gtype", ["subject", "session", "sessiononly", "run", "unit"])
def test_grp_psth_structs_matches_matlab(demo, gtype):
    d, G = demo
    ref = getattr(G, gtype)
    groups, names = grp_psth_structs(d, gtype)
    assert names == [str(s) for s in np.atleast_1d(ref.names)]
    assert [len(g) for g in groups] == list(np.atleast_1d(ref.n))
    assert [",".join(g) for g in groups] == [str(s) for s in np.atleast_1d(ref.members)]


@requires_demo
def test_plot_mpsth_xgrp_smoke(demo):
    d, _ = demo
    sub = {k: d[k] for k in list(d)[:40]}
    with contextlib.redirect_stdout(io.StringIO()):
        fig, axes, gnames, groups = plot_mpsth_xgrp(sub, group_type="subject", individual_psths=True)
    assert len(axes) == len(gnames) == len(groups)
    assert axes[0].get_title().endswith(f"n={len(groups[0])}")
    # list input with no names -> G1..Gn
    fig, axes, gnames, _ = plot_mpsth_xgrp(groups[:2])
    assert gnames == ["G1", "G2"]


@pytest.fixture(scope="module")
def synth():
    m = loadmat(FIX / "ref_psths2array_tuning.mat", squeeze_me=True, struct_as_record=False)
    P = {n: dict_to_psth(_mat_struct_to_dict(getattr(m["P"], n))) for n in ("m1s1r1", "m1s2r1", "m1s3r1")}
    return P, m


@pytest.mark.parametrize("args,a,b", [(("mean",), "A1", "B1"), (("sem", 0.5, [-0.5, 0.3]), "A2", "B2")])
def test_psths2array_matches_matlab(synth, args, a, b):
    P, m = synth
    var, *rest = args
    comb, borders = psths2array(P, var, ["m1s1r1", "m1s2r1", "m1s3r1"], *rest)
    np.testing.assert_allclose(comb, m[a], rtol=1e-12)
    np.testing.assert_array_equal(borders, m[b])


def test_psth2tuningfunc_and_remap_match_matlab(synth):
    P, m = synth
    _, rates, grp = psth2tuningfunc(P["m1s1r1"], 0, [0, 0.5], remap=[[1, 2, 3], [0.1, 1, 10]], plot_type="line")
    np.testing.assert_allclose(rates, m["rates"], rtol=1e-12)
    np.testing.assert_allclose(grp, m["rg"])
    _, rates_bar, _ = psth2tuningfunc(P["m1s1r1"], 0, [0, 0.5])
    np.testing.assert_allclose(rates_bar, m["rates"], rtol=1e-12)


def test_remap_array_nan_and_warning():
    np.testing.assert_allclose(remap_array([0, np.nan, 2], [np.nan, 0, 2], [9, 1, 3]), [1, 9, 3])
    with pytest.warns(UserWarning):
        out = remap_array([1, 5], [1], [2])
    np.testing.assert_allclose(out, [2, 5])
