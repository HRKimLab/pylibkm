# Structural/consistency tests for compute_avggrp's newly-ported test_diff
# branch (signrank/ranksum/kruskalwallis/friedman nonpar; ttest/ttest2/
# anova1 par -- see avggrp.py/plot_timecourse.py's own docstrings for the
# exact dispatch and what's still excluded: anova_rm, test_timediff,
# roc, FDR). NOT yet validated against a real MATLAB fixture -- that
# validation was interrupted mid-round by the MATLAB MCP engine becoming
# unresponsive (a real, external tool outage, not a code issue) -- see
# CLAUDE.md. These tests check internal consistency and known
# ground-truth-by-construction cases instead (a real group difference
# should be detected; identical groups should not).
import numpy as np
import pytest

from libtimeseries.avggrp import compute_avggrp


@pytest.fixture
def two_group_data():
    rng = np.random.default_rng(0)
    n_time = 50
    x = np.linspace(-1, 4, n_time)
    rate_rsp = rng.standard_normal((40, n_time))
    grp = np.concatenate([np.ones(20), np.full(20, 2.0)])
    # inject a real, obvious difference for t > 0 (x indices 20+)
    rate_rsp[20:, 20:] += 4.0
    return x, rate_rsp, grp


def test_test_diff_default_off_leaves_pdiff_nan(two_group_data):
    x, rate_rsp, grp = two_group_data
    psth = compute_avggrp(x, rate_rsp, grp)
    assert np.all(np.isnan(psth.pDiff))
    assert np.all(np.isnan(psth.pBaseDiff))


@pytest.mark.parametrize("test_type", ["nonpar", "par"])
def test_test_diff_unpaired_two_groups_detects_real_difference(two_group_data, test_type):
    x, rate_rsp, grp = two_group_data
    psth = compute_avggrp(x, rate_rsp, grp, test_diff=True, test_type=test_type, resample_bin=1)
    assert np.any(~np.isnan(psth.pDiff))
    # the injected difference lives at x-indices >= 20 (x > ~0.4s)
    late = psth.pDiff[psth.x > 1.0]
    assert np.nanmin(late) < 0.01
    # before the injected difference, groups should mostly not differ
    early = psth.pDiff[psth.x < -0.5]
    assert np.nanmean(early < 0.05) < 0.5


@pytest.mark.parametrize("test_type", ["nonpar", "par"])
def test_test_diff_unpaired_three_groups_runs(test_type):
    rng = np.random.default_rng(1)
    n_time = 30
    x = np.linspace(-1, 3, n_time)
    rate_rsp = rng.standard_normal((30, n_time))
    grp = np.concatenate([np.full(10, 1.0), np.full(10, 2.0), np.full(10, 3.0)])
    psth = compute_avggrp(x, rate_rsp, grp, test_diff=True, test_type=test_type, resample_bin=1)
    assert psth.pDiff.shape == (n_time,)
    assert np.any(~np.isnan(psth.pDiff))
    assert psth.pBaseDiff.shape == (3, n_time)


@pytest.mark.parametrize("test_type", ["nonpar", "par"])
def test_test_diff_paired_two_groups_runs(test_type):
    rng = np.random.default_rng(2)
    n_time = 20
    x = np.linspace(-1, 3, n_time)
    rate_rsp = rng.standard_normal((20, n_time))
    grp = np.concatenate([np.ones(10), np.full(10, 2.0)])
    psth = compute_avggrp(x, rate_rsp, grp, test_diff=True, test_type=test_type, btw_grp_test="paired", resample_bin=1)
    assert np.any(~np.isnan(psth.pDiff))


def test_test_diff_paired_nonpar_three_groups_uses_friedman():
    rng = np.random.default_rng(3)
    n_time = 15
    x = np.linspace(-1, 3, n_time)
    rate_rsp = rng.standard_normal((30, n_time))
    grp = np.concatenate([np.full(10, 1.0), np.full(10, 2.0), np.full(10, 3.0)])
    psth = compute_avggrp(x, rate_rsp, grp, test_diff=True, btw_grp_test="paired", resample_bin=1)
    assert np.any(~np.isnan(psth.pDiff))


def test_test_diff_paired_par_three_groups_not_ported():
    rng = np.random.default_rng(4)
    n_time = 10
    x = np.linspace(-1, 3, n_time)
    rate_rsp = rng.standard_normal((30, n_time))
    grp = np.concatenate([np.full(10, 1.0), np.full(10, 2.0), np.full(10, 3.0)])
    with pytest.raises(NotImplementedError):
        compute_avggrp(x, rate_rsp, grp, test_diff=True, test_type="par", btw_grp_test="paired", resample_bin=1)


def test_test_diff_rejects_unported_options(two_group_data):
    x, rate_rsp, grp = two_group_data
    with pytest.raises(NotImplementedError):
        compute_avggrp(x, rate_rsp, grp, test_timediff=True)
    with pytest.raises(NotImplementedError):
        compute_avggrp(x, rate_rsp, grp, roc=True)
    with pytest.raises(NotImplementedError):
        compute_avggrp(x, rate_rsp, grp, FDR=0.05)


def test_test_diff_resampling_matches_output_stride(two_group_data):
    """pDiff/pBaseDiff must go through the same resample_bin::resample_start_idx
    slicing as mean/sem/etc, so their length always matches psth.x."""
    x, rate_rsp, grp = two_group_data
    psth = compute_avggrp(x, rate_rsp, grp, test_diff=True, resample_bin=2)
    assert psth.pDiff.shape == psth.x.shape
    assert psth.pBaseDiff.shape[1] == psth.x.shape[0]


def test_plot_psma_sigmark_smoke():
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from libtimeseries.plot_timecourse import plot_psma

    rng = np.random.default_rng(5)
    n_time = 30
    x = np.linspace(-1, 3, n_time)
    rate_rsp = rng.standard_normal((20, n_time))
    rate_rsp[10:, 15:] += 5.0
    grp = np.concatenate([np.ones(10), np.full(10, 2.0)])
    psth = compute_avggrp(x, rate_rsp, grp, test_diff=True, resample_bin=1)

    fig, ax = plt.subplots()
    plot_psma(psth, ax=ax, mark_diff=True)
    squares = [ln for ln in ax.get_lines() if ln.get_marker() == "s"]
    assert len(squares) > 0
    plt.close(fig)

    fig, ax = plt.subplots()
    plot_psma(psth, ax=ax, mark_diff=False)
    squares_off = [ln for ln in ax.get_lines() if ln.get_marker() == "s"]
    assert len(squares_off) == 0
    plt.close(fig)
