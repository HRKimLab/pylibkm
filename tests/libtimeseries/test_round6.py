"""MATLAB-parity tests for round 6: plot_field_potential, plot_linesep,
plot_events, color_legend.

`ref_round6_fp_events.mat` (synthetic, Z:\\km_lab\\libkm read-only):
    rng(21); fp = randn(20000,4)*5 with a spike shape added at each trigger
    on channels 2 (full) and 3 (0.4x); 40 triggers, the first and last too
    close to the edge (dropped).
    i1 = plot_field_potential(fp, trig, -14, 17);
    i2 = ... 'realign', 1;   i3 = ... 'realign', 1, 'sub_avg', 1;
    i4 = plot_field_potential(fp, trig, -30, 30, 'plot_mode', 'best_unref');
         L4y = ydata of the first plot_linesep line, nL4 = # lines, yl4 = ylim
    plot_events(ax (tag 'raster'), ev, trigE, g, {'A','B'}) with trigE(4) = NaN;
         EA/EB = [xdata; ydata] of the two event marker lines.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pytest  # noqa: E402
from scipy.io import loadmat  # noqa: E402

from libtimeseries.field_potential import plot_field_potential  # noqa: E402
from libtimeseries.plot_timecourse import plot_events  # noqa: E402
from libtimeseries.plot_utils import color_legend, plot_linesep  # noqa: E402

FIX = Path(__file__).parent.parent / "fixtures" / "ref_round6_fp_events.mat"


@pytest.fixture(scope="module")
def m():
    return loadmat(FIX, squeeze_me=True, struct_as_record=False)


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


@pytest.mark.parametrize("key,kw", [("i1", {}), ("i2", {"realign": True}),
                                    ("i3", {"realign": True, "sub_avg": True})])
def test_plot_field_potential_all(m, key, kw, capsys):
    out = plot_field_potential(m["fp"], m["trig"], -14, 17, **kw)
    ref = m[key]
    assert out["best_unref_channel"] == ref.best_unref_channel
    assert out["best_unref_trough_or_peak"] == ref.best_unref_trough_or_peak
    np.testing.assert_allclose(out["unref_WF"], ref.unref_WF, rtol=1e-12)
    np.testing.assert_allclose(out["unref_avg_WF"], ref.unref_avg_WF, rtol=1e-12)
    assert "use 38 out of 40" in capsys.readouterr().out


def test_plot_field_potential_best_unref(m):
    fig, ax = plt.subplots()
    out = plot_field_potential(m["fp"], m["trig"], -30, 30, plot_mode="best_unref", ax=ax)
    assert out["best_unref_channel"] == m["i4"].best_unref_channel
    lines = ax.get_lines()
    assert len(lines) == m["nL4"]
    np.testing.assert_allclose(lines[0].get_ydata(), m["L4y"], rtol=1e-12)
    np.testing.assert_allclose(ax.get_ylim(), m["yl4"])


def test_plot_linesep_offsets():
    fig, ax = plt.subplots()
    h = plot_linesep([0, 1, 2], np.zeros((3, 2)), 10, ax=ax)
    assert [list(l.get_ydata()) for l in h] == [[10, 10, 10], [20, 20, 20]]
    assert ax.get_ylim() == (-10, 30)


def test_plot_events_raster_matches_matlab(m):
    fig, ax = plt.subplots()
    plot_events(ax, m["ev"], m["trigE"], m["g"], ["A", "B"])
    got = [np.vstack([l.get_xdata(), l.get_ydata()]) for l in ax.get_lines()]
    # Python draws points in trial order, MATLAB in sorted-row order, so
    # compare the drawn (x, row) points as sorted sets. NaN-x points are
    # invisible in both and are dropped.
    def pts(a):
        a = a[:, ~np.isnan(a[0])]
        return a[:, np.argsort(a[1])]

    for g_arr, ref in zip(got, (m["EA"], m["EB"])):
        np.testing.assert_allclose(pts(g_arr), pts(ref))


def test_plot_events_requires_header_and_psth_axis(m):
    fig, ax = plt.subplots()
    with pytest.raises(ValueError):
        plot_events(ax, m["ev"], m["trigE"])
    ax.set_gid("psth")
    med = plot_events(ax, {"A": m["ev"][:, 0]}, m["trigE"], m["g"])
    assert set(med) == {1.0, 2.0, 3.0}
    np.testing.assert_allclose([v[0] for v in med.values()], 0.2)


def test_color_legend():
    fig, ax = plt.subplots()
    ax.plot([0, 1], color="r", label="a")
    ax.plot([0, 1], color=(0, 0.5, 0), label="b")
    leg = ax.legend()
    color_legend(leg)
    assert [t.get_color() for t in leg.get_texts()] == ["r", (0, 0.5, 0)]
