"""plot_timecourse must raise, not silently ignore, MATLAB options/values it does not implement."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from libtimeseries.plot_timecourse import _UNPORTED_PLOT_TIMECOURSE_OPTIONS, plot_timecourse

RNG = np.random.default_rng(0)
TS = RNG.normal(size=20000)
TRIG = np.arange(1000, 19000, 1000.0)
GRP = np.r_[np.ones(9), 2 * np.ones(9)]


def _call(**kw):
    try:
        return plot_timecourse("stream", TS, TRIG, -500, 500, GRP, **kw)
    finally:
        plt.close("all")


@pytest.mark.parametrize("name", _UNPORTED_PLOT_TIMECOURSE_OPTIONS)
def test_unported_matlab_option_raises(name):
    with pytest.raises(NotImplementedError, match=name):
        _call(**{name: 1})


def test_unknown_option_is_type_error():
    with pytest.raises(TypeError, match="no_such_option"):
        _call(no_such_option=1)


@pytest.mark.parametrize("kw,exc", [(dict(plot_type="raster"), NotImplementedError),
                                    (dict(plot_type="psth"), NotImplementedError),
                                    (dict(plot_type="raw"), ValueError),
                                    (dict(event_on_raster="line"), NotImplementedError),
                                    (dict(event_on_raster="x"), ValueError),
                                    (dict(errbar_type="x"), ValueError)])
def test_unported_or_unknown_values_raise(kw, exc):
    with pytest.raises(exc):
        _call(**kw)


@pytest.mark.parametrize("eb", ["patch", "patch_tp", "line", "bar", "none"])
def test_all_matlab_errbar_types_draw(eb):
    r = plot_timecourse("stream", TS, TRIG, -500, 500, GRP, errbar_type=eb)
    assert len(r.axes[1].lines) >= 2
    plt.close("all")


# --- plot_mpsths / plot_mpsth_xneuron / compute_rate: same rule -------------------------
from libtimeseries.population import (  # noqa: E402
    _UNPORTED_PLOT_MPSTH_XNEURON_OPTIONS,
    _UNPORTED_PLOT_MPSTHS_OPTIONS,
    plot_mpsth_xneuron,
    plot_mpsths,
)
from libtimeseries.rate import compute_rate  # noqa: E402


@pytest.mark.parametrize("name", _UNPORTED_PLOT_MPSTHS_OPTIONS)
def test_plot_mpsths_unported_option_raises(name):
    with pytest.raises(NotImplementedError, match=name):
        plot_mpsths({}, **{name: 1})


def test_plot_mpsths_bad_plot_type_and_typo():
    with pytest.raises(ValueError):
        plot_mpsths({}, plot_type="raster")
    with pytest.raises(TypeError):
        plot_mpsths({}, no_such_option=1)


@pytest.mark.parametrize("name", _UNPORTED_PLOT_MPSTH_XNEURON_OPTIONS)
def test_plot_mpsth_xneuron_unported_option_raises(name):
    with pytest.raises(NotImplementedError, match=name):
        plot_mpsth_xneuron({}, **{name: 1})


def test_plot_mpsth_xneuron_plot_type():
    with pytest.raises(NotImplementedError):
        plot_mpsth_xneuron({}, plot_type="both")
    with pytest.raises(ValueError):
        plot_mpsth_xneuron({}, plot_type="x")


def test_compute_rate_bplotrawch_raises():
    with pytest.raises(NotImplementedError, match="bPlotRawCh"):
        compute_rate("stream", TS, TRIG, -500, 500, bPlotRawCh=1)
