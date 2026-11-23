"""Tests for libtimeseries/population.py (plot_mpsths.m/plot_mpsth_xneuron.m
+ their hard dependencies).

`str2unitkey5`, `sort_psth_structs`, `adjust_psth_range`, and
`homogenize_psths` are tested against real data
(`Z:\\km_lab\\libkm\\libtimeseries\\GCaMP_TrialOn.mat`, loaded via the
already-ported `load_psth`) and MATLAB-computed reference values
(`ref_population_gcamp.mat`). `get_mpsths_events` needs its own synthetic
fixture (`ref_population_events.mat`) since real `psth.event` fields are
MATLAB `table` objects that can't cross to Python at all (confirmed via
`scipy.io.loadmat` returning a `MatlabOpaque`) -- the MATLAB side exports
the table contents as plain arrays before saving, same workaround as
`demo/data/sample_session_event.mat`.

`plot_mpsths`/`plot_mpsth_xneuron`/`plot_continuous_array` only draw to a
matplotlib axis -- validated visually (see `demo/`), same split as
`plot_timecourse.py`'s plotting half. `filter_psth`/`plot_mpsths_table`
(added for `protocol_specific/DARamping/pop_DA_GCaMP_ramping.py`) get the
same structural/smoke-test treatment -- their real numeric logic
(`is_sk_member`/`is_uk_member`) already has real-MATLAB-compared tests in
`test_population_plots.py`.
"""
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

from libtimeseries.avggrp import Psth
from libtimeseries.psth_io import dict_to_psth, load_psth
from libtimeseries.population import (
    adjust_psth_range,
    cell2psths,
    combine_psth_trials,
    filter_psth,
    get_mpsths_events,
    homogenize_psths,
    plot_combined_psth_raws,
    plot_mpsths_foreach,
    plot_mpsths_table,
    plot_multiple_psths,
    remove_empty,
    set_mpsth_titles,
    sort_psth_structs,
    str2unitkey5,
)

FIXDIR = Path(__file__).parent.parent / "fixtures"
GCAMP_PATH = r"Z:\km_lab\libkm\libtimeseries\GCaMP_TrialOn.mat"


def _gcamp_available():
    return Path(GCAMP_PATH).exists()


requires_gcamp = pytest.mark.skipif(not _gcamp_available(), reason="GCaMP_TrialOn.mat not reachable (Z: drive)")


@pytest.fixture(scope="module")
def gcamp_ref():
    # squeeze_me=True: without it, cell-array-of-strings fields (real_names,
    # edge_names, sorted_names, homog_names) come back as nested 1-element
    # object arrays (e.g. array(['m110s9r2e0u1'], dtype='<U12')) instead of
    # plain strings.
    return loadmat(FIXDIR / "ref_population_gcamp.mat", squeeze_me=True)


@pytest.fixture(scope="module")
def gcamp_psths():
    raw = load_psth(GCAMP_PATH)
    return {name: dict_to_psth(d) for name, d in raw.items()}


def test_str2unitkey5_real_names_matches_matlab(gcamp_ref):
    names = [str(n).strip() for n in gcamp_ref["real_names"].ravel()]
    uk = str2unitkey5(names)
    np.testing.assert_allclose(uk, gcamp_ref["uk_real"])


def test_str2unitkey5_edge_cases_matches_matlab(gcamp_ref):
    """m112s23r1 (plain), m112c23r1 (cell-based), m112c23 (cell, no run),
    m112s23r1_VS_DS (trailing suffix, ignored) -- covers every non-FP/TT/_N
    branch of str2unitkey5.m."""
    names = [str(n).strip() for n in gcamp_ref["edge_names"].ravel()]
    uk = str2unitkey5(names)
    np.testing.assert_allclose(uk, gcamp_ref["uk_edge"])


def test_str2unitkey5_single_string_returns_2d():
    """MATLAB's `if ischar(s), s = {s}; end` means even a single name comes
    back as a [1, 5] array, not a flat [5]."""
    uk = str2unitkey5("m112s23r1")
    assert uk.shape == (1, 5)
    np.testing.assert_allclose(uk, [[112, 23, 1, -1, -1]])


def test_str2unitkey5_unparseable_name_warns_and_fills_nan():
    with pytest.warns(UserWarning, match="Failed to interpret unitkey"):
        uk = str2unitkey5(["not_a_unitkey_at_all"])
    assert np.all(np.isnan(uk))


@requires_gcamp
def test_sort_psth_structs_matches_matlab(gcamp_ref, gcamp_psths):
    expected = [str(n).strip() for n in gcamp_ref["sorted_names"].ravel()]
    names, psth_list = sort_psth_structs(gcamp_psths)
    assert names == expected
    assert len(psth_list) == len(expected)


@requires_gcamp
def test_adjust_psth_range_matches_matlab(gcamp_ref, gcamp_psths):
    names, psth_list = sort_psth_structs(gcamp_psths)
    p0, p1 = psth_list[0], psth_list[1]
    common_x = np.intersect1d(p0.x, p1.x)

    p1_adj, b_match = adjust_psth_range(common_x, p1)

    assert bool(b_match) == bool(gcamp_ref["bMatch"])
    ref_mean = gcamp_ref["p1_adj"]["mean"].item()
    ref_x = gcamp_ref["p1_adj"]["x"].item()
    np.testing.assert_allclose(p1_adj.mean.shape, ref_mean.shape)
    np.testing.assert_allclose(p1_adj.x, ref_x.ravel())
    np.testing.assert_allclose(p1_adj.mean[0, :5], ref_mean[0, :5], rtol=1e-4)


@requires_gcamp
def test_homogenize_psths_matches_matlab(gcamp_ref, gcamp_psths):
    homog, x, n_grp, flist, b_valid = homogenize_psths(gcamp_psths)

    assert n_grp == int(gcamp_ref["n_grp_h"])
    np.testing.assert_allclose(x, gcamp_ref["x_h"].ravel())
    expected_names = {str(n) for n in gcamp_ref["homog_names"]}
    assert set(homog.keys()) == expected_names

    first_name = sorted(homog.keys())[0]
    # first psth (alphabetically/unitkey5-sorted) should be m110s9r2e0u1
    assert first_name == "m110s9r2e0u1"
    np.testing.assert_allclose(homog[first_name].mean[0, :5], gcamp_ref["mean_first_psth_row1_first5"].ravel(), rtol=1e-3)


def test_homogenize_psths_all_none_when_no_valid_input():
    homog, x, n_grp, flist, b_valid = homogenize_psths({})
    assert homog == {}
    assert n_grp == 0


def _make_synth_psth(mean_row, grp, x=None):
    n_g = mean_row.shape[0]
    if x is None:
        x = np.arange(-1, 1.001, 0.1)
    return Psth(
        x=x,
        mean=mean_row,
        sem=np.full_like(mean_row, 0.1),
        std=np.full_like(mean_row, 0.1),
        numel=np.full_like(mean_row, 10.0),
        gname=np.arange(1, n_g + 1, dtype=float),
        gnumel=np.full(n_g, 10.0),
        n_grp=np.full(n_g, 10.0),
        rate_rsp=np.zeros((n_g * 10, x.size)),
        grp=np.repeat(np.arange(1, n_g + 1, dtype=float), 10),
        grpid=np.repeat(np.arange(1, n_g + 1, dtype=float), 10),
        cmap=np.zeros((n_g, 3)),
        n_color=n_g,
        idx_sorted_by_num=np.arange(1, n_g + 1),
        resample_bin=10,
    )


@pytest.fixture(scope="module")
def events_ref():
    return loadmat(FIXDIR / "ref_population_events.mat")


def test_get_mpsths_events_matches_matlab(events_ref):
    psths = {}
    for i, key in enumerate(["1", "2", "3"], start=1):
        n_g = events_ref[f"vstim{key}"].ravel().size
        p = _make_synth_psth(np.zeros((n_g, 21)), grp=None)
        p.event = {
            "VStimOn": events_ref[f"vstim{key}"].ravel(),
            "RewOn": events_ref[f"rewon{key}"].ravel(),
        }
        psths[f"m{i}s{i}r1"] = p

    combined = get_mpsths_events(psths, event_header=["VStimOn", "RewOn"])

    np.testing.assert_allclose(combined["VStimOn"], events_ref["combined_vstim"].ravel(), rtol=1e-4)
    np.testing.assert_allclose(combined["RewOn"], events_ref["combined_rewon"].ravel(), rtol=1e-4)


def test_get_mpsths_events_none_when_no_events():
    psths = {"m1s1r1": _make_synth_psth(np.zeros((2, 21)), grp=None)}
    assert get_mpsths_events(psths) is None


# --- set_mpsth_titles (pure string logic, no MATLAB reference needed) ------


def test_set_mpsth_titles_strips_common_mouse_id():
    titles = set_mpsth_titles(["m5s1r1", "m5s2r1", "m5s3r1"])
    assert titles == ["s1r1", "s2r1", "s3r1"]


def test_set_mpsth_titles_keeps_names_when_mixed_mice():
    names = ["m5s1r1", "m6s2r1"]
    assert set_mpsth_titles(names) == names


# --- adjust_psth_range(adjust_anyway=True) ---------------------------------


def test_adjust_psth_range_adjust_anyway_pads_with_nan_and_keeps_seconds():
    """Real MATLAB's adjust_anyway=true path is a confirmed bug (see
    CLAUDE.md "Known deviations") -- by the time modify_psth.m's
    'adjust_x' op runs, its own x argument has already been converted to
    milliseconds internally, and gets ismember-matched against psth.x
    (still in seconds) and then assigned directly to the returned psth.x.
    Verified empirically via the MATLAB MCP tool against real GCaMP data
    (ref_population_adjust_x_anyway.mat): the real output's x really is
    in milliseconds (e.g. -3000, not -3), and because ms-scale/seconds-scale
    values almost never coincide, the reindexed mean ends up almost
    entirely NaN except for a tiny coincidental cluster near x=0 -- not a
    useful "expand the psth" result, confirming this is unintentional
    rather than a deliberate design choice worth replicating. So this
    test verifies the *intended* behavior (hand-computed expected values,
    not compared against that literal MATLAB output) instead."""
    x = np.arange(-1.0, 1.001, 0.1)
    mean_row = np.arange(x.size * 2, dtype=float).reshape(2, x.size)
    p = _make_synth_psth(mean_row, grp=None, x=x)

    target_x = np.arange(-1.5, 1.501, 0.1)
    new_p, matched = adjust_psth_range(target_x, p, adjust_anyway=True)

    assert matched
    np.testing.assert_allclose(new_p.x, target_x)  # stays in seconds, not ms
    # first 5 target points (< -1.0) are outside p.x's range -> NaN
    assert np.all(np.isnan(new_p.mean[:, :5]))
    # last 5 target points (> 1.0) are outside p.x's range -> NaN
    assert np.all(np.isnan(new_p.mean[:, -5:]))
    # the overlapping region reproduces the original values exactly
    np.testing.assert_allclose(new_p.mean[:, 5:-5], p.mean)


def test_adjust_psth_range_adjust_anyway_matlab_bug_confirmed():
    """Loads the real (buggy) MATLAB reference generated for the test
    above's docstring claim, and confirms the specific symptoms describved
    there really are present -- a regression guard on the bug description
    itself, not a numeric-parity test (see the test above for why)."""
    ref = loadmat(FIXDIR / "ref_population_adjust_x_anyway.mat", squeeze_me=True)
    target_x = ref["target_x"]
    p0_adj_x = ref["p0_adj"].item()[0].ravel()  # 'x' is the first field
    # confirms the ms-scale bug: x is target_x*1000, not target_x
    np.testing.assert_allclose(p0_adj_x, target_x * 1000, atol=1e-6)


# --- combine_psth_trials.m --------------------------------------------------


def _psth_from_matstruct(s) -> Psth:
    return Psth(
        x=np.asarray(s.x, dtype=float),
        mean=np.asarray(s.mean, dtype=float),
        sem=np.asarray(s.sem, dtype=float),
        std=np.asarray(s.std, dtype=float),
        numel=np.asarray(s.numel, dtype=float),
        gname=np.atleast_1d(np.asarray(s.gname, dtype=float)),
        gnumel=np.atleast_1d(np.asarray(s.gnumel, dtype=float)),
        n_grp=np.asarray(s.n_grp, dtype=float),
        rate_rsp=np.asarray(s.rate_rsp, dtype=float),
        grp=np.atleast_1d(np.asarray(s.grp, dtype=float)),
        grpid=np.atleast_1d(np.asarray(s.grpid, dtype=float)),
        cmap=np.zeros((int(np.atleast_1d(s.n_grp)[0]), 3)),
        n_color=int(np.atleast_1d(s.n_grp)[0]),
        idx_sorted_by_num=np.arange(1, int(np.atleast_1d(s.n_grp)[0]) + 1),
        resample_bin=int(s.resample_bin),
    )


def test_combine_psth_trials_matches_matlab_synthetic():
    """Real MATLAB run (via MATLAB MCP tool) on 3 synthetic psths with
    genuinely different x ranges/group counts/trial counts
    (ref_population_combine_psth_trials_synth.mat) -- loaded directly from
    the saved fixture (not reconstructed via np.arange) so the x arrays
    are bit-identical to what MATLAB's own colon operator produced,
    avoiding floating-point intersect fragility between independently
    generated ranges."""
    ref = loadmat(FIXDIR / "ref_population_combine_psth_trials_synth.mat", squeeze_me=True, struct_as_record=False)
    synth = ref["synth"]
    cpsth = {name: _psth_from_matstruct(getattr(synth, name)) for name in ["psthA", "psthB", "psthC"]}

    x, rate_rsp, borders = combine_psth_trials(cpsth)

    np.testing.assert_allclose(x, np.atleast_1d(ref["x_s"]))
    np.testing.assert_allclose(rate_rsp, np.atleast_2d(ref["rate_rsp_s"]))
    np.testing.assert_allclose(borders, np.atleast_1d(ref["borders_s"]))


def test_combine_psth_trials_empty_returns_empty():
    x, rate_rsp, borders = combine_psth_trials({})
    assert x.size == 0
    assert rate_rsp.shape == (0, 0)
    assert borders.size == 0


# --- cell2psths.m / plot_multiple_psths.m / plot_mpsths_foreach.m ----------


def test_cell2psths_zips_names_and_skips_none():
    p1 = _make_synth_psth(np.zeros((1, 21)), grp=None)
    p2 = _make_synth_psth(np.zeros((1, 21)), grp=None)
    out = cell2psths(["m1s1r1", "m2s1r1", "m3s1r1"], [p1, None, p2])
    assert set(out.keys()) == {"m1s1r1", "m3s1r1"}
    assert out["m1s1r1"] is p1
    assert out["m3s1r1"] is p2


def test_cell2psths_duplicate_name_raises():
    p1 = _make_synth_psth(np.zeros((1, 21)), grp=None)
    with pytest.raises(ValueError, match="redundant name"):
        cell2psths(["m1s1r1", "m1s1r1"], [p1, p1])


def test_cell2psths_size_mismatch_raises():
    p1 = _make_synth_psth(np.zeros((1, 21)), grp=None)
    with pytest.raises(ValueError, match="should match"):
        cell2psths(["m1s1r1"], [p1, p1])


def test_plot_multiple_psths_forwards_to_plot_mpsths():
    import matplotlib

    matplotlib.use("Agg")
    p1 = _make_synth_psth(np.array([[1.0] * 21, [2.0] * 21]), grp=None)
    p2 = _make_synth_psth(np.array([[3.0] * 21, [4.0] * 21]), grp=None)
    avg_psth, psths = plot_multiple_psths([p1, p2], ["m1s1r1", "m2s1r1"])
    assert avg_psth is not None
    assert set(psths.keys()) == {"m1s1r1", "m2s1r1"}


@requires_gcamp
def test_plot_mpsths_foreach_splits_by_subject(gcamp_psths):
    """8 real GCaMP psths, all from different mice -- splitting by
    'subject' should produce 8 singleton groups."""
    import matplotlib

    matplotlib.use("Agg")
    fig, axes, titles = plot_mpsths_foreach(gcamp_psths, "subject")
    assert len(axes) == 8
    assert len(titles) == 8
    assert all(t.startswith("m") for t in titles)


def test_plot_mpsths_foreach_unknown_option_raises():
    p1 = _make_synth_psth(np.zeros((1, 21)), grp=None)
    with pytest.raises(ValueError, match="Unknown foreach option"):
        plot_mpsths_foreach({"m1s1r1": p1}, "bogus")


def test_plot_mpsths_foreach_empty_returns_none():
    assert plot_mpsths_foreach({}, "session") == (None, [], [])


# --- remove_empty.m / plot_combined_psth_raws.m -----------------------------


def test_remove_empty_drops_none_entries():
    p1 = _make_synth_psth(np.zeros((1, 21)), grp=None)
    out = remove_empty({"a": p1, "b": None, "c": p1})
    assert set(out.keys()) == {"a", "c"}


def test_plot_combined_psth_raws_combine_raws_false_matches_real_usage():
    """Both real callers found (pop_DA_GCaMP_ramping.m, pop_DASensor_ramping.m)
    always pass combine_raws=0 -- this is the branch that matters."""
    import matplotlib

    matplotlib.use("Agg")
    x = np.arange(-1.0, 1.001, 0.1)
    p1 = _make_synth_psth(np.zeros((1, x.size)), grp=None, x=x)
    p1.rate_rsp = np.random.default_rng(0).normal(size=(5, x.size))
    p2 = _make_synth_psth(np.zeros((1, x.size)), grp=None, x=x)
    p2.rate_rsp = np.random.default_rng(1).normal(size=(3, x.size))

    fig, axes = plot_combined_psth_raws({"m1s1r1": p1, "m2s1r1": p2}, combine_raws=False)
    assert len(axes) == 2
    assert axes[0].get_ylim() == (5, 0)
    assert axes[1].get_ylim() == (3, 0)


def test_plot_combined_psth_raws_combine_raws_true_smoke():
    import matplotlib

    matplotlib.use("Agg")
    x = np.arange(-1.0, 1.001, 0.1)
    p1 = _make_synth_psth(np.zeros((1, x.size)), grp=None, x=x)
    p1.rate_rsp = np.zeros((4, x.size))
    p2 = _make_synth_psth(np.zeros((1, x.size)), grp=None, x=x)
    p2.rate_rsp = np.zeros((3, x.size))

    ax = plot_combined_psth_raws({"m1s1r1": p1, "m2s1r1": p2}, combine_raws=True)
    assert ax is not None


# --- filter_psth.m / plot_mpsths_table.m ------------------------------------
# Surfaced by protocol_specific/DARamping/pop_DA_GCaMP_ramping.py --
# real callers (pop_DA_GCaMP_ramping.m: filter_psth is plot_mpsths_table's
# own internal dependency; plot_mpsths_table itself is called 3 times).
# Tested with synthetic data (structural/smoke tests, consistent with how
# this project treats plotting/orchestration functions vs. numeric-core
# ones -- filter_psth's own real logic (is_sk_member/is_uk_member) already
# has real-MATLAB-compared tests in test_population_plots.py).


def test_filter_psth_dataname_list_filter():
    psths = {"m1s1r1": _make_synth_psth(np.zeros((1, 21)), grp=None), "m2s1r1": _make_synth_psth(np.zeros((1, 21)), grp=None)}
    psth_in, psth_out = filter_psth(psths, ["m1s1r1"], verbose=False)
    assert set(psth_in) == {"m1s1r1"}
    assert set(psth_out) == {"m2s1r1"}


def test_filter_psth_none_filter_skipped():
    psths = {"m1s1r1": _make_synth_psth(np.zeros((1, 21)), grp=None)}
    psth_in, _ = filter_psth(psths, None, verbose=False)
    assert set(psth_in) == {"m1s1r1"}


def test_filter_psth_and_combines_multiple_filters():
    psths = {name: _make_synth_psth(np.zeros((1, 21)), grp=None) for name in ["m1s1r1", "m1s2r1", "m2s1r1"]}
    uk_filt = np.array([[1, np.nan, np.nan, np.nan, np.nan]])
    psth_in, _ = filter_psth(psths, ["m1s1r1", "m1s2r1", "m2s1r1"], uk_filt, verbose=False)
    assert set(psth_in) == {"m1s1r1", "m1s2r1"}


def test_plot_mpsths_table_returns_grid_of_axes():
    import matplotlib

    matplotlib.use("Agg")

    def mk():
        x = np.arange(-1, 1.001, 0.1)
        return _make_synth_psth(np.random.default_rng(0).normal(size=(1, x.size)), grp=None, x=x)

    lick = {"m1s1r1": mk(), "m2s1r1": mk()}
    loc = {"m1s1r1": mk(), "m2s1r1": mk()}
    neuron = {"m1s1r1": mk(), "m2s1r1": mk()}
    grid = [["animal", "1", "2"], ["TAG_A", "s1r1", "s1r1"]]

    figs, axes, avg_psths, psths_out = plot_mpsths_table(
        grid, ["TAG_A"], lick, loc, neuron, n_col=4, n_row=1, check_ginfo=False, individual_psths=False
    )

    assert len(figs) == 1
    assert axes.shape == (3, 1)
    assert len(avg_psths) == 3
    assert all(p is not None for p in avg_psths)


def test_plot_mpsths_table_paginates_every_n_col_tags():
    import matplotlib

    matplotlib.use("Agg")

    def mk():
        x = np.arange(-1, 1.001, 0.1)
        return _make_synth_psth(np.random.default_rng(0).normal(size=(1, x.size)), grp=None, x=x)

    psths_by_tag = {"m1s1r1": mk()}
    grid = [["animal", "1"], ["TAG_A", "s1r1"], ["TAG_B", "s1r1"], ["TAG_C", "s1r1"]]

    figs, axes, _avg, _psths = plot_mpsths_table(
        grid, ["TAG_A", "TAG_B", "TAG_C"], psths_by_tag, psths_by_tag, n_col=2, n_row=1, check_ginfo=False
    )

    # 3 tags, n_col=2 -> 2 pages (2 tags + 1 tag)
    assert len(figs) == 2
    assert axes.shape == (2, 3)
