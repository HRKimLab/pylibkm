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
`plot_timecourse.py`'s plotting half.
"""
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

from libtimeseries.avggrp import Psth
from libtimeseries.psth_io import dict_to_psth, load_psth
from libtimeseries.population import (
    adjust_psth_range,
    get_mpsths_events,
    homogenize_psths,
    set_mpsth_titles,
    sort_psth_structs,
    str2unitkey5,
)

FIXDIR = Path(__file__).parent / "fixtures"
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
