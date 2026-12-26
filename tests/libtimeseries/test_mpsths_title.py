"""plot_mpsths title: animal/dataset/trial counts (same in MATLAB)."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pytest

from libtimeseries.avggrp import compute_avggrp
from libtimeseries.population import count_mpsths_n, plot_mpsths, plot_mpsths_foreach

X = np.linspace(-1, 2, 31)


@pytest.fixture(autouse=True)
def _close():
    yield
    plt.close("all")


def _psth(grp, seed=0):
    grp = np.asarray(grp, dtype=float)
    return compute_avggrp(X, np.random.default_rng(seed).normal(size=(grp.size, X.size)), grp)


def _title(psths, **kw):
    _, ax = plt.subplots()
    plot_mpsths(psths, ax=ax, **kw)
    return ax.get_title().split("\n")


def test_one_mouse_and_several_mice():
    assert _title({"m5s1r1": _psth([1] * 6), "m5s2r1": _psth([1] * 4)}) == [
        "1 mouse, 2 datasets, 10 trials", "n=2/nHo=2/nTot=2 (nG=1)"]
    assert _title({"m5s1r1": _psth([1] * 6), "m6s1r1": _psth([1] * 4)})[0] == "2 mice, 2 datasets, 10 trials"


def test_trials_without_group_are_not_counted():
    p = _psth([1, 1, 1, 2, 2, np.nan, np.nan])
    assert count_mpsths_n({"m1s1r1": p})["n_trial"] == 5


def test_neurons_of_one_session_share_trials():
    ps = {"m1s1r1e1u1": _psth([1] * 6), "m1s1r1e1u2": _psth([1] * 5), "m1s2r1e1u1": _psth([1] * 4)}
    assert _title(ps)[0] == "1 mouse, 2 datasets, 10 trials, 3 neurons"


def test_names_without_animal_id():
    assert _title({"a": _psth([1] * 6), "b": _psth([1] * 4)}, psth_sort_format="no_sort")[0] == "2 datasets, 10 trials"


def test_dropped_psths_are_not_counted():
    # the 2-group psth is dropped by homogenize_psths
    ps = {"m1s1r1": _psth([1] * 6), "m2s1r1": _psth([1] * 4), "m3s1r1": _psth([1, 1, 2, 2])}
    assert _title(ps) == ["2 mice, 2 datasets, 10 trials", "n=2/nHo=2/nTot=3 (nG=1)"]
    # per_subject keeps the first session of each mouse
    ps = {"m1s1r1": _psth([1] * 6), "m1s2r1": _psth([1] * 4), "m2s1r1": _psth([1] * 3)}
    assert _title(ps, per_subject=1)[0] == "2 mice, 2 datasets, 9 trials"
    # NaN avg_grp: not averaged
    assert _title(ps, avg_grp=[1, 1, np.nan], psth_sort_format="no_sort")[0] == "1 mouse, 2 datasets, 10 trials"


def test_image_plot_has_counts():
    ps = {"m5s1r1": _psth([1] * 6), "m5s2r1": _psth([1] * 4)}
    t = _title(ps, plot_type="image")
    assert t[0] == "1 mouse, 2 datasets, 10 trials" and t[1].startswith("N=2/2")
    assert _title(ps, plot_type="image", title_style="simple")[0].startswith("N=2/2")


def test_title_style_option():
    ps = {"m5s1r1": _psth([1] * 6), "m5s2r1": _psth([1] * 4)}
    assert _title(ps, title_style="simple") == ["n=2/nHo=2/nTot=2 (nG=1)"]
    with pytest.raises(ValueError, match="title_style"):
        plot_mpsths(ps, title_style="x")


@pytest.mark.parametrize("kw, n_line", [({}, 1), ({"title_style": "detail"}, 2)])
def test_foreach_title(kw, n_line):
    # 'simple' by default; the tag does not overlap the title in either style
    ps = {"m5s1r1": _psth([1] * 6), "m6s2r1": _psth([1] * 4)}
    fig, axes, _ = plot_mpsths_foreach(ps, "subject", **kw)
    fig.canvas.draw()
    for ax in axes:
        assert len(ax.get_title().split("\n")) == n_line
        tag = next(t for t in ax.texts if t.get_text() in ("m5", "m6"))
        assert tag.get_window_extent().y0 >= ax.title.get_window_extent().y1
