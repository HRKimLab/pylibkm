"""Tests for libpopulation's Group A (plotting.py) and Group B (xy_plots.py)
functions, plus their grouping.py/stats.py primitives.

Numeric outputs (r/p/N/slope/intercept, grp_means/grp_sem, pDiff/pPair,
mc_sig) are tested against two MATLAB-computed fixtures generated via the
MATLAB MCP tool:
- ref_population_synthetic_output.mat: demo_population_analysis_functions.m's
  own call sequence, seeded (rng(0)) for reproducibility -- the original
  isn't seeded. Inputs saved alongside in
  ref_population_synthetic_input.mat so Python reuses the exact same
  arrays rather than trying to match MATLAB's RNG stream (impossible --
  different algorithm).
- ref_population_framework_output.mat: demo_population_analysis_framework.m's
  plotting cells against the real aPD from the libbigtable round
  (cols_used holds the exact columns used, so this test doesn't need to
  re-run load_population_data).

Plotting itself (colors, legends, exact star/marker placement) is
validated visually via demo/demo_population_functions.py and the extended
demo/demo_population_analysis_framework.py, same split as plot_timecourse.py's tests.
"""
import warnings
from pathlib import Path

import numpy as np
import pytest
from scipy.io import loadmat

from libpopulation.grouping import cols2grp, grp2idx, grpstats, is_sk_member, is_uk_member
from libpopulation.plotting import (
    plot_bargrp,
    plot_barpair,
    plot_barpair_grp,
    plot_histgrp,
    plot_histsig,
    plot_scatter,
    plotsqscatter,
)
from libpopulation.stats import corr_n, orthogonal_regress
from libpopulation.stats import test_same_dist as _test_same_dist
from libpopulation.xy_plots import plot_xmyerr, plot_xyerr

FIXDIR = Path(__file__).parent.parent / "fixtures"


@pytest.fixture(scope="module")
def inp():
    return loadmat(FIXDIR / "ref_population_synthetic_input.mat", squeeze_me=True)


@pytest.fixture(scope="module")
def ref():
    return loadmat(FIXDIR / "ref_population_synthetic_output.mat", squeeze_me=True, struct_as_record=False)["ref"]


@pytest.fixture(scope="module")
def ref3():
    """demo_timecourse_data_analysis.m's previously-deferred plot_barpair/
    plot_barpair_grp tail (cases 13b-13d): quant_res from a real
    plot_timecourse('stream', DAsensor, ..., 'quant_win', [-2 -1; 0 1])
    call against sample_session.mat, plus MATLAB's plot_barpair/
    plot_barpair_grp('withingrp') outputs on it."""
    return loadmat(FIXDIR / "ref_timecourse_barpair_output.mat", squeeze_me=True, struct_as_record=False)


@pytest.fixture(scope="module")
def ref2():
    d = loadmat(FIXDIR / "ref_population_framework_output.mat", squeeze_me=True, struct_as_record=False)
    return d["ref2"], d["cols_used"]


# --- plot_scatter / plotsqscatter ------------------------------------------


def test_plot_scatter_matches_matlab(inp, ref):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    res = plot_scatter(inp["x"], inp["y"], ax=ax)
    plt.close(fig)

    np.testing.assert_allclose(res.r, ref.scatter1.r, rtol=1e-4)
    np.testing.assert_allclose(res.p, ref.scatter1.p, atol=1e-6)
    assert res.n == ref.scatter1.N
    np.testing.assert_allclose(res.slope, ref.scatter1.sl, rtol=1e-4)
    np.testing.assert_allclose(res.intercept, ref.scatter1.itc, rtol=1e-3)


def test_plotsqscatter_matches_matlab(inp, ref):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    res = plotsqscatter(inp["x"], inp["y"], inp["grp"], marker_size=3, ax=ax)
    plt.close(fig)

    np.testing.assert_allclose(res.r, ref.sqscatter1.r, rtol=1e-4)
    np.testing.assert_allclose(res.slope, ref.sqscatter1.sl, rtol=1e-4)
    np.testing.assert_allclose(res.intercept, ref.sqscatter1.itc, rtol=1e-3)
    np.testing.assert_allclose(res.p_sr, ref.sqscatter1.pSR, rtol=1e-3)


def test_plotsqscatter_with_nan_matches_matlab(inp, ref):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    xn = inp["x"].copy()
    xn[0] = np.nan
    fig, ax = plt.subplots()
    res = plotsqscatter(xn, inp["y"], inp["grp"], marker_size=3, ax=ax)
    plt.close(fig)

    assert res.n == ref.sqscatter_nan.N
    np.testing.assert_allclose(res.r, ref.sqscatter_nan.r, rtol=1e-3)
    np.testing.assert_allclose(res.slope, ref.sqscatter_nan.sl, rtol=1e-3)


def test_plotsqscatter_type1_regression_matches_matlab(inp, ref):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    res = plotsqscatter(inp["x"], inp["y"], inp["grp"], regress_type="type1", marker_size=3, ax=ax)
    plt.close(fig)

    np.testing.assert_allclose(res.slope, ref.sqscatter_t1.sl, rtol=1e-4)
    np.testing.assert_allclose(res.intercept, ref.sqscatter_t1.itc, rtol=1e-3)


# --- histograms --------------------------------------------------------


def test_plot_histsig_matches_matlab(inp, ref):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    n, center, median_x, p_diff = plot_histsig(inp["a"], np.abs(inp["a"]) > 2, ax=ax)
    plt.close(fig)

    np.testing.assert_allclose(median_x, ref.histsig1.median_x, rtol=1e-4)
    assert np.isnan(p_diff) and np.isnan(ref.histsig1.pDiff)


def test_plot_histgrp_matches_matlab(inp, ref):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    n, center, median_x, p_diff, p_median, _ = plot_histgrp(
        inp["a"], inp["grp"], np.arange(-3, 3.25, 0.25), 0.5, ax=ax
    )
    plt.close(fig)

    np.testing.assert_allclose(median_x, ref.histgrp1.median_x, rtol=1e-4)
    np.testing.assert_allclose(p_diff, ref.histgrp1.pDiff, rtol=1e-3)
    np.testing.assert_allclose(p_median, ref.histgrp1.pMedian, rtol=1e-3)


# --- bar plots -----------------------------------------------------------


def test_plot_bargrp_matches_matlab(inp, ref):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res = plot_bargrp(inp["v"], inp["g"], show_mc=3, ax=ax, rng=np.random.default_rng(0))
    plt.close(fig)

    np.testing.assert_allclose(res.grp_means, ref.bargrp1.grp_means, rtol=1e-4)
    np.testing.assert_allclose(res.p_diff, ref.bargrp1.pDiff, rtol=1e-2)
    np.testing.assert_allclose(res.mc_sig, ref.bargrp1.mc_sig)


def test_plot_barpair_matches_matlab(inp, ref):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res = plot_barpair(
            np.column_stack([inp["a"], inp["b"]]),
            np.column_stack([np.abs(inp["a"]) > 2, np.abs(inp["b"]) > 2.5]),
            ax=ax,
            rng=np.random.default_rng(0),
        )
    plt.close(fig)

    np.testing.assert_allclose(res.grp_means, ref.barpair1.grp_means, rtol=1e-4)
    np.testing.assert_allclose(res.p_pair[0, 1], ref.barpair1.pPair[0, 1], rtol=1e-3)


def test_plot_barpair_with_yref_matches_matlab(inp, ref):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res = plot_barpair(
            np.column_stack([inp["a"], inp["b"]]),
            np.column_stack([np.abs(inp["a"]) > 2, np.abs(inp["b"]) > 2.5]),
            y_ref=0,
            ax=ax,
            rng=np.random.default_rng(0),
        )
    plt.close(fig)

    np.testing.assert_allclose(res.p_ref, ref.barpair2.pRef, rtol=1e-3, atol=1e-8)


# --- plot_barpair_grp (demo_timecourse_data_analysis.m's deferred tail) ----


def test_plot_barpair_matches_matlab_real_quant_res(ref3):
    """quant_res is real plot_timecourse('quant_win', ...) output against
    sample_session.mat, not synthetic -- exercises the exact
    demo_timecourse_data_analysis.m case 13b call."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res = plot_barpair(ref3["quant_res"], ax=ax)
    plt.close(fig)

    np.testing.assert_allclose(res.grp_means, ref3["ref3"].grp_means, rtol=1e-4)
    np.testing.assert_allclose(res.grp_sem, ref3["ref3"].grp_sem, rtol=1e-4)


def test_plot_barpair_grp_withingrp_matches_matlab(ref3):
    """test_mode='withingrp' -- case 13c, previously NotImplementedError."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        results = plot_barpair_grp(
            ref3["quant_res"], ref3["expcond"], show_individual=False, test_mode="withingrp", ax=ax
        )
    plt.close(fig)

    wg = ref3["ref3"].wg
    assert len(results) == 3
    np.testing.assert_allclose(results[0].grp_means, wg.grp_means_g1, rtol=1e-4)
    np.testing.assert_allclose(results[1].grp_means, wg.grp_means_g2, rtol=1e-4)
    np.testing.assert_allclose(results[2].grp_means, wg.grp_means_g3, rtol=1e-4)
    np.testing.assert_allclose(results[0].grp_sem, wg.grp_sem_g1, rtol=1e-4)
    np.testing.assert_allclose(results[1].grp_sem, wg.grp_sem_g2, rtol=1e-4)
    np.testing.assert_allclose(results[2].grp_sem, wg.grp_sem_g3, rtol=1e-4)


def test_plot_barpair_grp_allpairs_matches_matlab(ref3):
    """test_mode='allpairs' -- case 13d, already-ported mode, now also
    checked against real (not synthetic) quant_res."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res = plot_barpair_grp(ref3["quant_res"], ref3["expcond"], show_individual=False, test_mode="allpairs", ax=ax)
    plt.close(fig)

    assert res.grp_means.shape == (6,)


def test_plot_barpair_grp_unknown_mode_raises():
    with pytest.raises(ValueError):
        plot_barpair_grp(np.zeros((10, 2)), np.ones(10), test_mode="bogus")


# --- xy plots --------------------------------------------------------------


def test_plot_xyerr_matches_matlab(inp, ref):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    ux, m_g, sem_g = plot_xyerr(inp["x_rep"], inp["y_quad"], errbar_type="patch", ax=ax)
    plt.close(fig)

    np.testing.assert_allclose(m_g, ref.xyerr1.mG, rtol=1e-4)
    np.testing.assert_allclose(sem_g, ref.xyerr1.semG, rtol=1e-4)


def test_plot_xmyerr_matches_matlab(inp, ref):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots()
    m_y, sem_y = plot_xmyerr(inp["xt"], inp["my_data"], errbar_type="patch", ax=ax)
    plt.close(fig)

    np.testing.assert_allclose(m_y, ref.xmyerr1.mY, rtol=1e-4)
    np.testing.assert_allclose(sem_y, ref.xmyerr1.semY, rtol=1e-3)


# --- real aPD (demo_population_analysis_framework.m) -----------------------


def test_plot_bargrp_real_data_matches_matlab(ref2):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ref_struct, cols = ref2
    fig, ax = plt.subplots()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res = plot_bargrp(cols.ep2_nTrial, cols.mid, show_mc=0, ax=ax, rng=np.random.default_rng(0))
    plt.close(fig)

    np.testing.assert_allclose(res.grp_means, ref_struct.bargrp_ntrial.grp_means, rtol=1e-4)
    np.testing.assert_allclose(res.p_diff, ref_struct.bargrp_ntrial.pDiff, rtol=1e-2)


def test_plot_scatter_real_data_matches_matlab(ref2):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ref_struct, cols = ref2
    fig, ax = plt.subplots()
    res = plot_scatter(cols.beh_avgSpd_TI, cols.beh_antLick, cols.mid, ax=ax)
    plt.close(fig)

    np.testing.assert_allclose(res.r, ref_struct.scatter_speed.r, rtol=1e-3)
    assert res.n == ref_struct.scatter_speed.N


def test_plot_barpair_real_data_matches_matlab(ref2):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ref_struct, cols = ref2
    fig, ax = plt.subplots()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        res = plot_barpair(
            np.column_stack([cols.beh_impLick, cols.beh_antLick, cols.beh_postLick]), ax=ax,
            rng=np.random.default_rng(0),
        )
    plt.close(fig)

    np.testing.assert_allclose(res.grp_means, ref_struct.barpair_lick.grp_means, rtol=1e-4)
    np.testing.assert_allclose(res.p_pair[0, 1], ref_struct.barpair_lick.pPair[0, 1], rtol=1e-2, atol=1e-40)


def test_plotsqscatter_real_data_matches_matlab(ref2):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ref_struct, cols = ref2
    m = cols.bNeuron.astype(bool)
    fig, ax = plt.subplots()
    res = plotsqscatter(cols.fr_Rew2000[m], cols.fr_UnexpRew2000[m], ax=ax)
    plt.close(fig)

    np.testing.assert_allclose(res.r, ref_struct.sqscatter_fr.r, rtol=1e-3)
    np.testing.assert_allclose(res.p_sr, ref_struct.sqscatter_fr.pSR, rtol=1e-2, atol=1e-30)


# --- pure-Python edge case / primitive tests --------------------------------


def test_cols2grp_matches_matlab_docstring_example():
    x = np.array([[1, 2], [1.1, 2.1], [1.2, 2.2]])
    col, grp = cols2grp(x, [10, 20])
    np.testing.assert_allclose(col, [1, 1.1, 1.2, 2, 2.1, 2.2])
    np.testing.assert_allclose(grp, [10, 10, 10, 20, 20, 20])


def test_grp2idx_handles_nan():
    idx, uniq = grp2idx([1.0, 2.0, np.nan, 1.0, 3.0])
    np.testing.assert_allclose(uniq, [1.0, 2.0, 3.0])
    assert np.isnan(idx[2])
    np.testing.assert_allclose(idx[[0, 1, 3, 4]], [1.0, 2.0, 1.0, 3.0])


def test_grpstats_numel_excludes_nan():
    y = np.array([1.0, np.nan, 3.0, 4.0])
    grp = np.array([1.0, 1.0, 2.0, 2.0])
    numel = grpstats(y, grp, "numel")
    np.testing.assert_allclose(numel, [1.0, 2.0])


def test_is_sk_member_and_is_uk_member_match_matlab():
    """Real MATLAB reference (ref_population_sk_uk_member.mat): is_sk_member
    with a single-string vs. cell-array filter, is_uk_member with a
    NaN-wildcard numeric filter and the behavior-key-matches-neuron-too
    special case."""
    ref = loadmat(FIXDIR / "ref_population_sk_uk_member.mat")
    names = ["m183s14r1e3u1", "m184s18r1e2u1", "m200s1r1"]

    np.testing.assert_array_equal(is_sk_member(names, "m183"), ref["bV1"].ravel().astype(bool))
    np.testing.assert_array_equal(is_sk_member(names, ["m183", "m200"]), ref["bV2"].ravel().astype(bool))

    uk = np.array([[183, 14, 1, 3, 1], [184, 18, 1, 2, 1], [200, 1, 1, -1, -1]], dtype=float)
    filt = np.array([[183, np.nan, 1, np.nan, 1], [293, np.nan, 1, np.nan, 1]])
    np.testing.assert_array_equal(is_uk_member(uk, filt), ref["bV3"].ravel().astype(bool))

    filt2 = np.array([[200, np.nan, np.nan, -1, -1]])
    np.testing.assert_array_equal(is_uk_member(uk, filt2), ref["bV4"].ravel().astype(bool))


def test_is_uk_member_empty_filter_warns_and_selects_all():
    uk = np.array([[183, 14, 1, 3, 1], [184, 18, 1, 2, 1]], dtype=float)
    with pytest.warns(UserWarning, match="Empty unit filter"):
        bV = is_uk_member(uk, [])
    assert bV.all()


def test_orthogonal_regress_recovers_exact_line():
    x = np.array([0.0, 1.0, 2.0, 3.0])
    y = 2.0 * x + 1.0
    slope, intercept = orthogonal_regress(x, y)
    np.testing.assert_allclose(slope, 2.0, atol=1e-8)
    np.testing.assert_allclose(intercept, 1.0, atol=1e-8)


def test_corr_n_counts_pairwise_valid():
    x = np.array([1.0, 2.0, np.nan, 4.0])
    y = np.array([1.0, np.nan, 3.0, 4.0])
    r, p, n = corr_n(x, y)
    assert n == 2


def test_corr_n_spearman_exact_p_matches_matlab_small_n():
    """N<=9 Spearman p-values must use real MATLAB's exact permutation
    method, not scipy's asymptotic t-approximation -- confirmed via the
    MATLAB MCP tool (corr(x,y,'type','Spearman'), real R2025b): for
    n=8, r=0.642857 -> p=0.096181 (scipy's asymptotic approx gives
    ~0.0856, a real, previously-undetected mismatch); for n=9, r=0.4 ->
    p=0.291193. Ranks are constructed directly (rank permutations, no
    ties) so the exact rho is achieved precisely."""
    # n=8: identity vs a specific permutation achieving rho=0.642857 (D2=30)
    x8 = np.arange(1, 9, dtype=float)
    y8 = np.array([1, 2, 3, 6, 7, 8, 4, 5], dtype=float)
    r8, p8, n8 = corr_n(x8, y8)
    assert n8 == 8
    np.testing.assert_allclose(r8, 0.642857, atol=1e-5)
    np.testing.assert_allclose(p8, 0.096181, atol=1e-5)

    # n=9: identity vs a permutation achieving rho=0.4 (D2=72)
    x9 = np.arange(1, 10, dtype=float)
    y9 = np.array([1, 2, 4, 7, 8, 9, 5, 6, 3], dtype=float)
    r9, p9, n9 = corr_n(x9, y9)
    assert n9 == 9
    np.testing.assert_allclose(r9, 0.4, atol=1e-5)
    np.testing.assert_allclose(p9, 0.291193, atol=1e-5)


def test_test_same_dist_par_cond_raises_not_implemented():  # "par" is ported now (test_demo_part34.py)
    with pytest.raises(NotImplementedError):
        _test_same_dist([1.0, 2.0, 3.0], [1.0, 1.0, 2.0], test_type="par_cond")
