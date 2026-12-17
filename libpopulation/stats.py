# Nonparametric statistics core used by libpopulation's plotting functions
# -- test_same_dist.m (nonparametric path only), corrN.m, GenRegLineData.m,
# and a closed-form equivalent of the external regress_perp.m. See
# CLAUDE.md for the parametric-path scope decision (test_same_dist.m's
# own test_type='par' remains unported) and the closed-form-vs-lsqnonlin
# deviation for orthogonal regression.
#
# Also carries kruskalwallis/ttest_1samp/ttest_paired/ttest2/anova1 --
# real, MATLAB-function-name-matched wrappers for libtimeseries/
# compute_avggrp.m's test_diff dispatch (its own nonpar/par x
# unpaired/paired branches), not test_same_dist.m's -- same
# "libtimeseries depends on libpopulation for shared MATLAB-parity
# statistical primitives" precedent already established for
# signrank/ranksum/friedman_test (all real MATLAB Statistics Toolbox
# functions, not libpopulation-specific logic, just homed here since
# that's where the first ports of this kind landed).
from __future__ import annotations

import warnings
from dataclasses import dataclass
from functools import lru_cache
from itertools import permutations

import numpy as np
from scipy import stats as sp_stats

from .grouping import grp2idx, grpname


def signrank(x, y=None) -> float:
    """MATLAB signrank-compatible Wilcoxon signed-rank test: MATLAB's
    default switches from its exact method to a normal approximation
    above a sample-size threshold. Confirmed empirically via the MATLAB
    MCP tool (not documented precisely in `help signrank`): N<=15 exact,
    N>=16 approximate -- scipy.stats.wilcoxon's own 'auto' heuristic uses
    a different cutoff, so this must be selected explicitly to match real
    MATLAB output."""
    diffs = np.asarray(x, dtype=float) if y is None else np.asarray(x, dtype=float) - np.asarray(y, dtype=float)
    diffs = diffs[~np.isnan(diffs)]
    if diffs.size == 0:
        return np.nan
    if not np.any(diffs):
        return 1.0  # MATLAB signrank returns p=1 when every difference is zero (scipy: NaN for N>15)
    method = "exact" if diffs.size <= 15 else "approx"
    return float(sp_stats.wilcoxon(diffs, method=method).pvalue)


def ranksum(x, y) -> float:
    """MATLAB ranksum-compatible Wilcoxon rank-sum (Mann-Whitney U) test:
    confirmed empirically via the MATLAB MCP tool that MATLAB's default
    switches from exact to a normal approximation once min(n1,n2) >= 10 --
    scipy.stats.mannwhitneyu's own 'auto' heuristic differs, so this must
    be selected explicitly to match real MATLAB output."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[~np.isnan(x)]
    y = y[~np.isnan(y)]
    if x.size == 0 or y.size == 0:
        return np.nan
    method = "exact" if min(x.size, y.size) <= 9 else "asymptotic"
    return float(sp_stats.mannwhitneyu(x, y, alternative="two-sided", method=method).pvalue)


def kruskalwallis(*groups) -> float:
    """MATLAB kruskalwallis-compatible p-value (Kruskal-Wallis H-test,
    the unpaired/nonparametric >2-group case). No exact-vs-approximate
    threshold quirk to match (unlike signrank/ranksum) -- a direct
    scipy.stats.kruskal wrap, NaN-dropped per group."""
    clean = [np.asarray(g, dtype=float) for g in groups]
    clean = [g[~np.isnan(g)] for g in clean]
    clean = [g for g in clean if g.size]
    if len(clean) < 2:
        return np.nan
    return float(sp_stats.kruskal(*clean).pvalue)


def ttest_1samp(x, mu: float = 0.0) -> float:
    """MATLAB ttest(x)-compatible one-sample p-value (H0: mean(x)==mu) --
    compute_avggrp.m's own pBaseDiff use is against paired differences,
    i.e. mu=0 (testing whether the difference from baseline is 0)."""
    x = np.asarray(x, dtype=float)
    x = x[~np.isnan(x)]
    if x.size < 2:
        return np.nan
    return float(sp_stats.ttest_1samp(x, mu).pvalue)


def ttest_paired(x, y) -> float:
    """MATLAB ttest(x,y)-compatible paired-samples p-value (H0:
    mean(x-y)==0) -- MATLAB's 2-argument ttest is a paired test, a
    different function from ttest2 (independent samples, below)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    valid = ~np.isnan(x) & ~np.isnan(y)
    x, y = x[valid], y[valid]
    if x.size < 2:
        return np.nan
    return float(sp_stats.ttest_rel(x, y).pvalue)


def ttest2(x, y) -> float:
    """MATLAB ttest2-compatible two-sample (unpaired, unequal-variance
    not assumed -- MATLAB's default 'Vartype','equal') p-value."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x = x[~np.isnan(x)]
    y = y[~np.isnan(y)]
    if x.size < 2 or y.size < 2:
        return np.nan
    return float(sp_stats.ttest_ind(x, y).pvalue)


def anova1(*groups) -> float:
    """MATLAB anova1-compatible one-way ANOVA p-value (the unpaired/
    parametric >2-group case). A direct scipy.stats.f_oneway wrap,
    NaN-dropped per group."""
    clean = [np.asarray(g, dtype=float) for g in groups]
    clean = [g[~np.isnan(g)] for g in clean]
    clean = [g for g in clean if g.size]
    if len(clean) < 2:
        return np.nan
    return float(sp_stats.f_oneway(*clean).pvalue)


def test_same_dist(x, grp, test_type: str = "nonpar", sig_crit: float = 0.05):
    """Port of test_same_dist.m (test_type 'nonpar' or 'par').

    test_type='par' (test_same_dist.m:59-96): p_diff = one-way ANOVA
    (anova1), mc_comparison = MATLAB multcompare's default Tukey-Kramer
    intervals ([i, j, is_sig], is_sig when the interval excludes 0),
    mc_means = [group mean, sqrt(MSE/n)] like multcompare's 2nd output,
    p_pair stays NaN (MATLAB fills it only in the nonpar branch). Groups
    failing a kstest on their z-scores trigger a warning, as in MATLAB.
    'par_cond' raises (it errors in MATLAB too: "not implemented yet").

    Returns (p_diff, b_non_equal_var, mc_comparison, mc_means, p_pair):
    - p_diff: Mann-Whitney U (2 groups) or Kruskal-Wallis (>2 groups) p-value.
    - b_non_equal_var: always False -- test_same_dist.m computes a Levene's-test
      p-value (`pEqualVar`) and warns on it, but never actually assigns it to
      `bNonEqualVar` before using that variable to pick between ranksum/kstest2.
      Confirmed by reading the source: `bNonEqualVar = false;` is set once and
      never reassigned, so the kstest2 branch is dead code in real MATLAB --
      replicated here as always-ranksum to match real MATLAB's actual (if
      accidental) behavior rather than the evidently-intended one, since
      matching output on real data is what parity testing checks.
    - mc_comparison: [n_pairs, 3] array of [i, j, is_sig] (1-based group
      indices, matching MATLAB's convention -- these are used directly as
      bar-plot x-positions downstream, not array indices).
    - mc_means: None for 'nonpar' (not used downstream); see 'par' above.
    - p_pair: [n_cond, n_cond] pairwise Mann-Whitney U p-values, upper
      triangular, NaN elsewhere. No multiple-comparison correction --
      matches MATLAB's own "I do not compensate for multiple comparisons"
      comment in the nonparametric branch.
    """
    if test_type not in ("nonpar", "par"):
        raise NotImplementedError(f"test_same_dist: test_type={test_type!r} is not implemented (MATLAB errors too)")

    x = np.atleast_1d(np.asarray(x, dtype=float))
    grp = np.atleast_1d(np.asarray(grp, dtype=float))
    b_valid = ~np.isnan(x) & ~np.isnan(grp)
    x = x[b_valid]
    grp = grp[b_valid]

    grpid, uniq = grp2idx(grp)
    gname = grpname(uniq)
    n_cond = int(np.max(grpid)) if grpid.size else 0

    b_non_equal_var = False
    p_pair = np.full((n_cond, n_cond), np.nan)
    p_diff = np.nan
    mc_comparison = np.empty((0, 3))

    if len(gname) == 2:
        n1 = np.count_nonzero(grpid == 1)
        n2 = np.count_nonzero(grpid == 2)
        if n1 == 0 or n2 == 0:
            warnings.warn("test_same_dist: 1/2 group is empty. skip test")
            return p_diff, b_non_equal_var, mc_comparison, None, p_pair
    elif len(gname) > 2 and x.size > np.unique(grp).size:
        pass
    else:
        warnings.warn("test_same_dist: group # is not appropriate for test. skip")
        return p_diff, b_non_equal_var, mc_comparison, None, p_pair
    if len(gname) == x.size:
        warnings.warn(f"# of group ({len(gname)}) == # of data ({x.size}). not enough # per group. skip.")
        return p_diff, b_non_equal_var, mc_comparison, None, p_pair

    # Equal-variance diagnostic (Levene's test on deviations from the group
    # mean, matching MATLAB's vartestn(...,'TestType','LeveneAbsolute')) --
    # warning only; see b_non_equal_var docstring note above.
    levene_groups = [x[grpid == (i + 1)] for i in range(n_cond)]
    levene_groups = [g[~np.isnan(g)] for g in levene_groups if np.count_nonzero(~np.isnan(g)) > 1]
    if len(levene_groups) >= 2:
        _, p_equal_var = sp_stats.levene(*levene_groups, center="mean")
        if p_equal_var < sig_crit:
            warnings.warn(f"equal variance condition does not meet (P={p_equal_var:.2g})")

    if test_type == "par":
        return _test_same_dist_par(x, grpid, n_cond, sig_crit, b_non_equal_var, p_pair)

    if len(gname) == 2:
        g1 = x[grpid == 1]
        g2 = x[grpid == 2]
        p_diff = ranksum(g1, g2)
    else:
        groups = [x[grpid == (i + 1)] for i in range(n_cond)]
        groups = [g for g in groups if g.size]
        p_diff = float(sp_stats.kruskal(*groups).pvalue)

    rows = []
    for i_r in range(1, n_cond + 1):
        for i_c in range(i_r + 1, n_cond + 1):
            g1 = x[grpid == i_r]
            g2 = x[grpid == i_c]
            if g1.size == 0 or g2.size == 0:
                continue
            p = ranksum(g1, g2)
            p_pair[i_r - 1, i_c - 1] = p
            rows.append([i_r, i_c, float(p < sig_crit)])
    mc_comparison = np.array(rows) if rows else np.empty((0, 3))

    return p_diff, b_non_equal_var, mc_comparison, None, p_pair


def _test_same_dist_par(x, grpid, n_cond, sig_crit, b_non_equal_var, p_pair):
    """test_same_dist.m's 'par' branch: anova1 + multcompare (Tukey-Kramer)."""
    groups = [x[grpid == (i + 1)] for i in range(n_cond)]
    p_diff = anova1(*groups)

    # normality check per group (kstest on z-scores, warning only)
    bad = []
    for i, g in enumerate(groups):
        if g.size > 1 and np.std(g, ddof=1) > 0:
            z = (g - g.mean()) / np.std(g, ddof=1)
            if sp_stats.kstest(z, "norm").pvalue < sig_crit:
                bad.append(i + 1)
    if bad:
        warnings.warn("test_same_diff: grpid %s does not meet normality assumption "
                      "(Kolmogorov-Smirnov test, kstest)" % " ".join(str(b) for b in bad))

    ns = np.array([g.size for g in groups], dtype=float)
    means = np.array([g.mean() for g in groups])
    dfe = ns.sum() - n_cond
    mse = sum(((g - g.mean()) ** 2).sum() for g in groups) / dfe
    mc_means = np.column_stack([means, np.sqrt(mse / ns)])

    ci = sp_stats.tukey_hsd(*groups).confidence_interval(confidence_level=1 - sig_crit)
    rows = []
    for i in range(n_cond):
        for j in range(i + 1, n_cond):
            lo, hi = ci.low[i, j], ci.high[i, j]
            rows.append([i + 1, j + 1, float(lo * hi > 0)])
    mc_comparison = np.array(rows) if rows else np.empty((0, 3))
    return p_diff, b_non_equal_var, mc_comparison, mc_means, p_pair


@lru_cache(maxsize=None)
def _exact_spearman_d2_dist(n: int) -> tuple[tuple[int, ...], tuple[int, ...]]:
    """Exact null distribution of D2 = sum((i-pi(i))^2) over all n!
    permutations pi of {1..n} (no ties). Depends only on n, so cached --
    the n=9 case takes ~2s to enumerate (362880 permutations) the first
    time, instant afterward."""
    ident = np.arange(1, n + 1)
    counts: dict[int, int] = {}
    for perm in permutations(range(1, n + 1)):
        d2 = int(np.sum((ident - np.array(perm)) ** 2))
        counts[d2] = counts.get(d2, 0) + 1
    items = sorted(counts.items())
    return tuple(d2 for d2, _ in items), tuple(cnt for _, cnt in items)


def _exact_spearman_p(r: float, n: int) -> float:
    """Exact two-sided p-value for Spearman's rho via full permutation
    enumeration of the null distribution of D2 = sum((i-pi(i))^2), using
    rho = 1 - 6*D2/(n*(n^2-1)) (no ties). Confirmed via the MATLAB MCP
    tool to match real MATLAB's corr(x,y,'type','Spearman') exactly for
    n<=9 -- MATLAB itself switches from this exact method to some other
    (unverified, likely Edgeworth-series) approximation at n=10, which
    this function does NOT reproduce; n>=10 stays on corr_n's scipy
    asymptotic-t fallback, a real but small (empirically <0.01,
    shrinking to ~0 by n~20) residual gap. See CLAUDE.md."""
    d2_vals, counts = _exact_spearman_d2_dist(n)
    d2_vals = np.asarray(d2_vals, dtype=float)
    counts = np.asarray(counts, dtype=float)
    total = counts.sum()
    d2_obs = (1.0 - r) * n * (n**2 - 1) / 6.0
    p_le = counts[d2_vals <= d2_obs + 1e-6].sum() / total
    p_ge = counts[d2_vals >= d2_obs - 1e-6].sum() / total
    return float(min(1.0, 2.0 * min(p_le, p_ge)))


def corr_n(x, y=None, method: str = "spearman"):
    """Port of corrN.m: wraps a correlation with valid (non-NaN,
    pairwise-excluded) N counting. Returns (r, p, N).

    Spearman p-values for 2<=N<=9 with no ties use exact permutation
    enumeration (see _exact_spearman_p) instead of scipy.stats.spearmanr's
    asymptotic t-approximation -- a real, previously-undetected precision
    gap found by comparing this project's plot_scatter/plotsqscatter
    output against real MATLAB at small N (corr_n itself had almost no
    direct numeric test coverage before this). N>=10 or any ties still
    use the asymptotic approximation; see _exact_spearman_p's docstring
    for why that residual gap wasn't closed too.
    """
    x = np.atleast_1d(np.asarray(x, dtype=float))
    y = x if y is None else np.atleast_1d(np.asarray(y, dtype=float))
    valid = ~np.isnan(x) & ~np.isnan(y)
    n = int(np.count_nonzero(valid))
    if n < 2:
        return np.nan, np.nan, n
    if method == "spearman":
        r, p = sp_stats.spearmanr(x[valid], y[valid])
        if 2 <= n <= 9 and not np.isnan(r):
            xv, yv = x[valid], y[valid]
            if np.unique(xv).size == n and np.unique(yv).size == n:
                p = _exact_spearman_p(float(r), n)
    elif method == "pearson":
        r, p = sp_stats.pearsonr(x[valid], y[valid])
    else:
        raise ValueError(f"Unknown correlation method: {method!r}")
    return float(r), float(p), n


def orthogonal_regress(x, y):
    """Closed-form equivalent of the external regress_perp.m
    (Z:\\km_lab\\km_export\\regress_type2\\, not in the ported libkm tree --
    see CLAUDE.md): minimizes the sum of squared perpendicular
    point-to-line distances. The real regress_perp.m does this iteratively
    via lsqnonlin (confirmed by reading regress_slope.m/regress_int.m/
    point2line.m); this is the exact closed-form 2D total-least-squares
    solution instead -- same optimum, no iteration, validated numerically
    against real MATLAB's regress_perp output.

    Returns (slope, intercept).
    """
    x = np.atleast_1d(np.asarray(x, dtype=float))
    y = np.atleast_1d(np.asarray(y, dtype=float))
    mx = np.mean(x)
    my = np.mean(y)
    dx = x - mx
    dy = y - my
    sxx = np.sum(dx * dx)
    syy = np.sum(dy * dy)
    sxy = np.sum(dx * dy)
    if sxy == 0:
        slope = np.inf if sxx < syy else 0.0
    else:
        slope = (syy - sxx + np.sqrt((syy - sxx) ** 2 + 4 * sxy**2)) / (2 * sxy)
    intercept = my - slope * mx
    return float(slope), float(intercept)



def regress_perp(x, y, alpha: float = 0.05, n_boot: int = 1000, rng=None):
    """Port of regress_perp.m (km_export/regress_type2, option 1 = free
    intercept): orthogonal regression slope/intercept (orthogonal_regress)
    plus bootstrap (1000 resamples) confidence intervals and Pearson r/p,
    like MATLAB's [b, a, bint, aint, r, p].

    MATLAB takes the round(alpha/2*n)-th and round((1-alpha/2)*n)-th sorted
    bootstrap values (1-based) and truncates the sorted samples at the first
    NaN; done the same way here. Bootstrap draws come from numpy (`rng`),
    not MATLAB's bootstrp, so CIs differ slightly between the two.
    """
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    b, a = orthogonal_regress(x, y)
    if np.isnan(b) or np.isnan(a):
        raise ValueError("The program failed to extact slope and intercept from the data set via least square")
    rng = np.random.default_rng(rng)
    n = x.size
    idx = rng.integers(0, n, size=(n_boot, n))
    boot = np.array([orthogonal_regress(x[i], y[i]) for i in idx])

    def _ci(v):
        v = np.sort(v)  # NaNs sort last, like MATLAB sort
        nan_at = np.flatnonzero(np.isnan(v))
        if nan_at.size:
            v = v[: nan_at[0] + 1]
        k = v.size
        lo = int(_round_half_away(alpha / 2 * k)) - 1
        hi = int(_round_half_away((1 - alpha / 2) * k)) - 1
        return np.array([v[lo], v[hi]])

    bint, aint = _ci(boot[:, 0]), _ci(boot[:, 1])
    r, p = sp_stats.pearsonr(x, y)
    return b, a, bint, aint, float(r), float(p)


def _round_half_away(v):
    return np.sign(v) * np.floor(np.abs(v) + 0.5)

def friedman_test(x) -> float:
    """Friedman's test (chi-square approximation), for use where
    scipy.stats.friedmanchisquare's hard "at least 3 samples" requirement
    doesn't match MATLAB's friedman.m -- plot_barpair.m calls it with
    nCond==2 too (its own comment notes the k=2 p-value differs from a
    plain signed-rank test, implying it's a real, allowed case in real
    MATLAB, not an error). Same chi-square-approximation formula scipy
    uses internally, just without the >=3-column restriction.

    x: [n_blocks, k_treatments], no NaN.
    """
    x = np.asarray(x, dtype=float)
    n, k = x.shape
    if k < 2:
        return np.nan
    ranks = sp_stats.rankdata(x, axis=1)
    rank_sums = ranks.sum(axis=0)
    stat = (12.0 / (n * k * (k + 1))) * np.sum(rank_sums**2) - 3 * n * (k + 1)
    return float(sp_stats.chi2.sf(stat, k - 1))


def gen_reg_line_data(slope: float, intercept: float, xl, yl=None) -> np.ndarray:
    """Port of GenRegLineData.m: 10 (x, y) points along a regression line,
    clipped to the intersection of the given x-range and the x-range
    implied by the given y-range."""
    if yl is None:
        yl = xl
    xl = np.asarray(xl, dtype=float)
    yl = np.asarray(yl, dtype=float)
    xl_by_yl = np.sort((yl - intercept) / slope)

    xl_final = np.empty(2)
    xl_final[0] = xl[0] if xl[0] > xl_by_yl[0] else xl_by_yl[0]
    xl_final[1] = xl_by_yl[1] if xl[1] > xl_by_yl[1] else xl[1]

    x = np.linspace(xl_final[0], xl_final[1], 10)
    y = slope * x + intercept
    return np.column_stack([x, y])


@dataclass
class OlsResult:
    b: np.ndarray
    r2: float
    f_stat: float
    p_overall: float
    err_var: float
    coef_se: np.ndarray
    coef_t: np.ndarray
    coef_p: np.ndarray


def ols_regress(x, y) -> OlsResult:
    """Closed-form OLS regression, standing in for MATLAB's Statistics
    Toolbox `regress`/`glmfit` (neither is a real libkm file -- confirmed
    via the MATLAB MCP tool that both resolve to the toolbox install, not
    a Z:\\km_lab override). pop_DASensor_ramping.m calls both back-to-back
    on the same X/y (`glmfit` with its default Gaussian/identity link is
    the same fit as OLS); only `glmfit`'s `STATS.p` (per-coefficient
    p-values from coefficient t-tests) is actually read by name in the
    real script, but `regress`'s own `stats = [R2 F p err_var]` (`p`
    being the *overall*-model F-test p-value, a different quantity from
    any single coefficient's p) is included here too for completeness.

    `x` is `[n_obs, n_predictor]` with NO intercept column -- one is
    added automatically (matching `glmfit`'s default; this project's own
    call sites pass `regress`'s explicit `[ones(size(Y)) X]` form but
    `glmfit`'s bare `X`, so this takes the bare form for both)."""
    x = np.atleast_2d(np.asarray(x, dtype=float))
    if x.shape[0] == 1:
        x = x.T
    y = np.atleast_1d(np.asarray(y, dtype=float)).ravel()
    b_valid = ~np.isnan(y) & ~np.any(np.isnan(x), axis=1)
    x = x[b_valid]
    y = y[b_valid]
    n = x.shape[0]
    xd = np.column_stack([np.ones(n), x])
    n_coef = xd.shape[1]

    b, _, _, _ = np.linalg.lstsq(xd, y, rcond=None)
    resid = y - xd @ b
    ss_res = np.sum(resid**2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    r2 = 1.0 - ss_res / ss_tot if ss_tot > 0 else np.nan

    dof_resid = n - n_coef
    dof_reg = n_coef - 1
    err_var = ss_res / dof_resid if dof_resid > 0 else np.nan
    if dof_reg > 0 and dof_resid > 0 and np.isfinite(r2) and r2 < 1:
        f_stat = (r2 / dof_reg) / ((1 - r2) / dof_resid)
        p_overall = float(sp_stats.f.sf(f_stat, dof_reg, dof_resid))
    else:
        f_stat, p_overall = np.nan, np.nan

    xtx_inv = np.linalg.inv(xd.T @ xd)
    coef_se = np.sqrt(np.diag(xtx_inv) * err_var) if dof_resid > 0 else np.full(n_coef, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        coef_t = b / coef_se
        coef_p = 2.0 * sp_stats.t.sf(np.abs(coef_t), dof_resid) if dof_resid > 0 else np.full(n_coef, np.nan)

    return OlsResult(b=b, r2=r2, f_stat=f_stat, p_overall=p_overall, err_var=err_var,
                      coef_se=coef_se, coef_t=coef_t, coef_p=coef_p)


def anova_rm(X) -> np.ndarray:
    """Port of km_export/anova_rm.m for a single [subject, condition] matrix
    (MATLAB's non-cell call, s=1): one-way repeated-measures ANOVA.
    Returns [pT, pSG] like MATLAB (pT = condition effect, pSG = subjects).
    NaN anywhere propagates to NaN, as MATLAB's plain sum() does."""
    X = np.asarray(X, dtype=float)
    n, t = X.shape
    y = X.sum() / (n * t)
    y_j = X.sum(axis=0) / n  # per condition
    y_i = X.sum(axis=1) / t  # per subject
    ss_t = n * np.sum((y_j - y) ** 2)
    ss_sg = t * np.sum((y_i - y) ** 2)
    ss_r = np.sum((X - y_j[None, :] - y_i[:, None] + y) ** 2)
    ms_t = ss_t / (t - 1)
    ms_sg = ss_sg / (n - 1)
    ms_r = ss_r / ((n - 1) * (t - 1))
    with np.errstate(divide="ignore", invalid="ignore"):
        f_t = ms_t / ms_r
        f_sg = ms_sg / ms_r
    p_t = 1 - sp_stats.f.cdf(f_t, t - 1, (n - 1) * (t - 1))
    p_sg = 1 - sp_stats.f.cdf(f_sg, n - 1, (n - 1) * (t - 1))
    return np.array([p_t, p_sg])


def fdr_bh(pvals, q: float = 0.05, method: str = "pdep"):
    """Port of km_export/fdr_bh.m (Benjamini & Hochberg 1995 / Benjamini &
    Yekutieli 2001). Returns (h, crit_p, adj_ci_cvrg, adj_p) like MATLAB.

    NaNs are kept the way MATLAB's code treats them: they count toward m
    (the number of tests), sort last (stable sort, same as MATLAB's sort),
    and come back as NaN in adj_p. compute_avggrp passes p-value rows full
    of NaN (untested timepoints), so this matters for parity."""
    pvals = np.asarray(pvals, dtype=float)
    s = pvals.shape
    flat = pvals.ravel()
    if np.any(flat < 0):
        raise ValueError("Some p-values are less than 0.")
    if np.any(flat > 1):
        raise ValueError("Some p-values are greater than 1.")
    sort_ids = np.argsort(flat, kind="stable")
    p_sorted = flat[sort_ids]
    unsort_ids = np.argsort(sort_ids, kind="stable")
    m = p_sorted.size
    k = np.arange(1, m + 1)
    if method.lower() == "pdep":
        thresh = k * q / m
        wtd_p = m * p_sorted / k
    elif method.lower() == "dep":
        denom = m * np.sum(1.0 / k)
        thresh = k * q / denom
        wtd_p = denom * p_sorted / k
    else:
        raise ValueError("Argument 'method' needs to be 'pdep' or 'dep'.")

    adj_p = np.full(m, np.nan)
    wtd_sindex = np.argsort(wtd_p, kind="stable")
    wtd_sorted = wtd_p[wtd_sindex]
    nextfill = 0  # 0-based version of MATLAB's nextfill=1
    for kk in range(m):
        idx = wtd_sindex[kk]
        if idx >= nextfill:
            adj_p[nextfill:idx + 1] = wtd_sorted[kk]
            nextfill = idx + 1
            if nextfill >= m:
                break
    adj_p = adj_p[unsort_ids].reshape(s)

    rej = p_sorted <= thresh
    if not np.any(rej):
        crit_p = 0.0
        h = pvals * 0
        adj_ci_cvrg = np.nan
    else:
        max_id = np.flatnonzero(rej)[-1]
        crit_p = p_sorted[max_id]
        h = pvals <= crit_p
        adj_ci_cvrg = 1 - thresh[max_id]
    return h, crit_p, adj_ci_cvrg, adj_p


def auroc(x, y, n_thresh: int = 100) -> float:
    """Port of km_export/UchidaLab/NeuronClusteringTools/auROC.m (area
    under the ROC curve, x vs y, from n_thresh evenly spaced thresholds).
    Only the auc output -- the shuffle p-value (2nd output) isn't used by
    compute_avggrp. Like MATLAB, NaNs are ignored by min/max and by the
    `>` counts but still counted in the lengths used to normalise."""
    x = np.asarray(x, dtype=float).ravel()
    y = np.asarray(y, dtype=float).ravel()
    if not np.any(~np.isnan(x)) or not np.any(~np.isnan(y)):
        return np.nan
    z = np.concatenate([x, y])
    thresh = np.linspace(np.nanmin(z), np.nanmax(z), n_thresh)
    fa = (y[None, :] > thresh[:, None]).sum(axis=1)[::-1] / y.size
    hit = (x[None, :] > thresh[:, None]).sum(axis=1)[::-1] / x.size
    fa = fa.astype(float)
    hit = hit.astype(float)
    fa[0] = hit[0] = 0.0
    fa[-1] = hit[-1] = 1.0
    return float(np.trapezoid(hit, fa) if hasattr(np, "trapezoid") else np.trapz(hit, fa))


def partialcorr(x, y, z):
    """Stand-in for MATLAB's partialcorr(x, y, z) with vector x, y and a vector
    or [n, k] matrix z (default 'type','Pearson', 'rows','all'): the Pearson
    correlation of x and y after regressing both on [1 z], with the t-test on
    n - 2 - k degrees of freedom. Returns (rho, pval). Like MATLAB's default,
    a NaN anywhere gives NaN."""
    x = np.asarray(x, float).ravel()
    y = np.asarray(y, float).ravel()
    z = np.asarray(z, float).reshape(x.size, -1)
    if np.isnan(x).any() or np.isnan(y).any() or np.isnan(z).any():
        return np.nan, np.nan
    design = np.column_stack([np.ones(x.size), z])
    rx = x - design @ np.linalg.lstsq(design, x, rcond=None)[0]
    ry = y - design @ np.linalg.lstsq(design, y, rcond=None)[0]
    rho = float(np.dot(rx, ry) / np.sqrt(np.dot(rx, rx) * np.dot(ry, ry)))
    df = x.size - 2 - z.shape[1]
    t = rho * np.sqrt(df / max(1.0 - rho**2, np.finfo(float).tiny))
    pval = float(2 * sp_stats.t.sf(abs(t), df))
    return rho, pval
