"""MATLAB-parity tests for the three draw_refs.m/ytick fixes found and
fixed during the libutil scoping round (see CLAUDE.md's libutil scope
note and "Known deviations"):
- plot_timecourse.py:plot_psma no longer draws an extra y=0 reference line
  draw_refs.m's y_ref=NaN branch (called by plot_timecourse.m's
  orchestrator, not plot_psma.m itself) explicitly skips.
- plot_timecourse.py:plot_raster_array now draws the y=n_trial boundary
  reference line draw_refs(0, 0, n_trial, ax) draws in real MATLAB.
- libpopulation/plotting.py:plot_histgrp now forces integer y-ticks when
  the count range is small (yl(2)<=5), matching plot_histgrp.m:198.

Fixtures (ref_libutil_drawrefs.mat) are random data (rng-seeded in MATLAB)
run through the real MATLAB functions via the MATLAB MCP tool, capturing
the actual reference-line/tick artifacts (via findobj(ax,'tag','ref') and
get(gca,'ytick')) rather than just eyeballing rendered PNGs.
"""
from pathlib import Path

import matplotlib
import numpy as np
import pytest
from scipy.io import loadmat

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from libpopulation.plotting import plot_histgrp
from libtimeseries.plot_timecourse import plot_raster_array, plot_timecourse

FIXDIR = Path(__file__).parent.parent / "fixtures"


@pytest.fixture(autouse=True)
def _close_figures():
    # plot_histgrp (like its MATLAB source) falls back to plt.gca() when no
    # ax is given -- a stray figure left open by an earlier test would
    # otherwise get silently reused and contaminate its ylim/ticks.
    plt.close("all")
    yield
    plt.close("all")


@pytest.fixture(scope="module")
def ref():
    return loadmat(FIXDIR / "ref_libutil_drawrefs.mat", squeeze_me=True)


def _hlines(ax):
    return [ln for ln in ax.lines if ln.get_transform() == ax.get_yaxis_transform()]


def _vlines(ax):
    return [ln for ln in ax.lines if ln.get_transform() == ax.get_xaxis_transform()]


def test_plot_raster_array_reflines_match_matlab(ref):
    """MATLAB: draw_refs(0, 0, n_trial, ax) draws both a vline at x=0 and
    an hline at y=n_trial (confirmed via findobj(ax,'tag','ref') against
    the real function -- 2 ref lines, x=[0,0], y=[n_trial,n_trial])."""
    ax = plot_raster_array(ref["x"], ref["array_resp"], ref["grp_idx"], skip_nan=False)

    vlines = _vlines(ax)
    hlines = _hlines(ax)
    assert len(vlines) == 1
    assert len(hlines) == 1
    np.testing.assert_allclose(vlines[0].get_xdata(), [0.0, 0.0])
    np.testing.assert_allclose(hlines[0].get_ydata(), [float(ref["n_trial"]), float(ref["n_trial"])])


def test_plot_histgrp_forces_integer_yticks_matches_matlab_small_n(ref):
    """MATLAB: plot_histgrp.m:198 -- yl(2)<=5 forces ytick(0:1:ceil(yl(2))).
    Real MATLAB output for this fixture: ylim=[0,5], ytick=[0,1,2,3,4,5]."""
    fig, ax = plt.subplots()
    n, center, median_x, p_diff, p_median, ax = plot_histgrp(ref["x_hist"], ref["grp_hist"], ref["edges_hist"], ax=ax)

    yl = ax.get_ylim()
    assert yl[1] <= 5.01  # matches MATLAB's forcing condition being triggered
    np.testing.assert_allclose(sorted(ax.get_yticks()), ref["yt_small"])


def test_plot_timecourse_psma_has_only_vline_matches_matlab(ref):
    """MATLAB: plot_timecourse.m:516 draw_refs(0, 0, NaN, ax_psth) draws
    only the x=0 vline (y_ref=NaN is explicitly skipped by draw_refs.m) --
    confirmed via findobj on the real psth axis: exactly 1 ref line, no
    hline. This is the plot_psma extra-axhline(0) bug fix."""
    res = plot_timecourse(
        "stream",
        ref["ts_resp"],
        ref["trigger"],
        float(ref["trial_start"]),
        float(ref["trial_end"]),
        ref["grp_tc"],
    )
    ax_psth = res.axes[1]

    vlines = _vlines(ax_psth)
    hlines = _hlines(ax_psth)
    assert len(vlines) == 1
    assert len(hlines) == 0
    np.testing.assert_allclose(vlines[0].get_xdata(), [0.0, 0.0])
