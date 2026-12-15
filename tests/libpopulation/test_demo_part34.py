"""MATLAB parity for what demo_timecourse_data_analysis.m Parts 3-4 needed:
test_same_dist / plot_barpair with test_type='par', and the demo's own
quantification (mpsths2rate on GCaMP_TrialOn.mat + plot_barpair nonpar/par).

Fixture ref_demo_part34.mat was made with the real MATLAB functions
(test_same_dist.m, plot_barpair.m, mpsths2rate.m) via the MATLAB MCP tool:
- bp_*: rng(5) 12x3 matrix (one NaN) through plot_barpair(x,[],0,'test_type','par')
- tsd3_*: the same values stacked, through test_same_dist(...,'test_type','par')
- tsd_*: rng(6), 4 groups of unequal n (10/14/9/11), test_same_dist par
  (some Tukey-Kramer pairs significant, some not)
- da_bef_rew/q_*: the demo's `mpsths2rate(d,'RewOn',[-1 0])`, then
  plot_barpair (nonpar) on it and plot_barpair(...,'test_type','par')
"""
from pathlib import Path
import warnings

import matplotlib

matplotlib.use("Agg")
import numpy as np
import pytest
from scipy.io import loadmat

from libpopulation.plotting import plot_barpair
from libpopulation import stats as _stats

REF = loadmat(Path(__file__).parents[1] / "fixtures" / "ref_demo_part34.mat")
GCAMP_PATH = Path(r"Z:\km_lab\libkm\libtimeseries\GCaMP_TrialOn.mat")
DEMO_EVENTS = Path(__file__).parents[2] / "demo" / "data" / "gcamp_trialon_events.mat"


@pytest.fixture(autouse=True)
def _quiet():
    import matplotlib.pyplot as plt

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        yield
    plt.close("all")


def test_plot_barpair_par_matches_matlab():
    r = plot_barpair(REF["bp_x"], test_type="par", rng=np.random.default_rng(0))
    np.testing.assert_allclose(r.p_diff, REF["bp_par_pDiff"].item(), rtol=1e-12)
    np.testing.assert_allclose(r.p_pair, REF["bp_par_pPair"], rtol=1e-12, equal_nan=True)
    np.testing.assert_allclose(r.grp_means, REF["bp_par_gm"].ravel(), rtol=1e-12)


@pytest.mark.parametrize("prefix,v,g", [
    ("tsd3", lambda: REF["bp_x"].T.ravel(), lambda: np.repeat([1, 2, 3], 12)),
    ("tsd", lambda: REF["tsd_v"].ravel(), lambda: REF["tsd_g"].ravel()),
])
def test_test_same_dist_par_matches_matlab(prefix, v, g):
    p_diff, _, mc, mc_means, p_pair = _stats.test_same_dist(v(), g(), test_type="par")
    np.testing.assert_allclose(p_diff, REF[f"{prefix}_pD"].item(), rtol=1e-12)
    np.testing.assert_array_equal(mc, REF[f"{prefix}_mc"])
    np.testing.assert_allclose(mc_means, REF[f"{prefix}_mcm"], rtol=1e-12)
    assert np.all(np.isnan(p_pair))  # MATLAB fills pPair only for nonpar


def test_test_same_dist_par_cond_raises():
    with pytest.raises(NotImplementedError):
        _stats.test_same_dist([1.0, 2, 3, 4], [1, 1, 2, 2], test_type="par_cond")


@pytest.mark.skipif(not GCAMP_PATH.exists(), reason="GCaMP_TrialOn.mat not reachable (Z: drive)")
def test_demo_quantify_matches_matlab():
    import sys

    sys.path.insert(0, str(Path(__file__).parents[2] / "demo"))
    from demo_timecourse_data_analysis import load_gcamp_population

    from libtimeseries.psth2rate import mpsths2rate

    da = mpsths2rate(load_gcamp_population(), "RewOn", [-1, 0])
    np.testing.assert_allclose(da, REF["da_bef_rew"], rtol=1e-10)

    r = plot_barpair(da, rng=np.random.default_rng(0))
    np.testing.assert_allclose(r.p_diff, REF["q_pD"].item(), rtol=1e-10)
    np.testing.assert_allclose(r.p_pair, REF["q_pP"], rtol=1e-10, equal_nan=True)

    # MATLAB's par call runs on `tb`, read back from SaveResults' text file
    # (fewer digits), so go through the same save/read round trip.
    import tempfile

    from libbigtable.population_data import read_cell_data_key, save_results

    with tempfile.TemporaryDirectory() as tmp:
        f = Path(tmp) / "sample_data_summary2.dat"
        save_results(f, [f"m0s{i + 1}r1" for i in range(da.shape[0])], ["CELL", "V1", "V2", "V3"], da)
        tb, _, _ = read_cell_data_key(f, ["CELL", "V1", "V2", "V3"])
    r = plot_barpair(tb, None, 0, test_type="par", rng=np.random.default_rng(0))  # the demo's own call
    np.testing.assert_allclose(r.p_diff, REF["q_par_pD"].item(), rtol=1e-10)
    np.testing.assert_allclose(r.p_pair, REF["q_par_pP"], rtol=1e-10, equal_nan=True)


POP_LOCONV = Path(r"Z:\km_lab\libkm\libtimeseries\pop_neuron_LocOnV.mat")
DATASET_TSV = Path(r"Y:\NeuRLab\BatchFiles\example_dataset_table2 - sheet1.tsv")


@pytest.mark.skipif(not (POP_LOCONV.exists() and DATASET_TSV.exists()), reason="demo Part 3 data not reachable")
def test_demo_part3_filter_group_mpsths_matches_matlab():
    """Part 3's last cell: VR_SPD2 psths, keep groups [1 1 0], plot_mpsths.
    Some sessions lack a group at some timepoints, so the paired signrank
    must give NaN there (compute_avggrp.m:204-208) -- it used to crash."""
    import sys

    sys.path.insert(0, str(Path(__file__).parents[2] / "demo"))
    from demo_timecourse_data_analysis import load_pop_neuron_loconv

    from libbigtable.tabular_dataset import get_datanames, load_tabular_dataset_info
    from libtimeseries.population import filter_psth, plot_mpsths
    from libtimeseries.psth_ops import filter_psth_group

    t_d = load_tabular_dataset_info(DATASET_TSV)
    spd, _ = filter_psth(load_pop_neuron_loconv(), get_datanames(t_d, "VR_SPD2")[0])
    avg, _ = plot_mpsths(filter_psth_group(spd, np.array([1, 1, 0], dtype=bool)))
    np.testing.assert_allclose(avg.x, REF["spd2_x"].ravel(), rtol=1e-12)
    np.testing.assert_allclose(np.ravel(avg.pDiff), REF["spd2_pDiff"].ravel(), rtol=1e-10, equal_nan=True)
    np.testing.assert_allclose(avg.pBaseDiff, REF["spd2_pBaseDiff"], rtol=1e-10, equal_nan=True)
