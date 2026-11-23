# Tests for libutil/setfig.py -- panel-layout arithmetic checked against
# real MATLAB's get_panel_layout.m formula (hand-derived, no fixture:
# pure layout math), plus gna()'s sequencing/overflow behavior.
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pytest

from libutil.setfig import gna, setfig


@pytest.fixture(autouse=True)
def _close_figs():
    yield
    plt.close("all")


def test_setfig_explicit_grid_and_gna_sequencing():
    setfig(2, 3, "my title")
    axes = [gna() for _ in range(6)]
    assert len(axes) == 6
    assert len(set(map(id, axes))) == 6  # all distinct axes
    assert plt.gcf()._suptitle.get_text() == "my title"


def test_gna_raises_when_grid_exhausted():
    setfig(1, 2)
    gna()
    gna()
    with pytest.raises(IndexError):
        gna()


def test_setfig_auto_layout_matches_get_panel_layout_formula():
    # get_panel_layout.m, orient=0: nPanel<=6 -> (2,3)
    setfig(6)
    assert gna().get_subplotspec().get_gridspec().nrows == 2
    plt.close("all")

    # nPanel==4 -> (2,2)
    setfig(4)
    gs = gna().get_subplotspec().get_gridspec()
    assert (gs.nrows, gs.ncols) == (2, 2)


def test_setfig_ignores_orient_f_positional_arg():
    # matches a literally-ported `setfig(h, v, title, orient_f)` call site
    setfig(2, 2, "t", 0)
    ax = gna()
    assert ax is not None
