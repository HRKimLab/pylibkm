# libkm MATLAB vs. pylibkm Python: known numeric differences

A running log of confirmed, empirically-characterized differences between real MATLAB
(`Z:\km_lab\libkm`) and this project's Python port (`pylibkm`). Each entry covers what
differs, why, how large the effect is, and what (if anything) was done about it. See
`CLAUDE.md`'s own "Known deviations" section for the terser, code-comment-adjacent version
of each entry below — this document is for the deeper empirical investigations behind them.

## 1. `corr_n`'s Spearman p-value: exact vs. approximate, characterized across N=4-20

**What differs.** `libpopulation/stats.py`'s `corr_n(x, y, method="spearman")` wraps
`scipy.stats.spearmanr`, whose p-value is *always* an asymptotic t-distribution
approximation, regardless of sample size. Real MATLAB's `corr(x, y, 'type', 'Spearman')`
instead computes an **exact** p-value (full permutation enumeration of the correlation's
null distribution) for small, tie-free samples, and switches to a different — not yet
identified, likely the AS 89 Edgeworth-series method (Best & Roberts 1975) — approximation
above some N. The two methods diverge meaningfully below roughly N=20.

**How it was found.** A real, visible mismatch in a `pop_DASensor_ramping.py` scatter
legend (N=10, r=0.64): MATLAB showed `p=0.054`, this port showed `p=0.048`. `corr_n` had
almost no direct numeric test coverage of its own before this — only an N-counting check —
and every existing fixture that exercises it indirectly (via `plot_scatter`/`plotsqscatter`)
happened to use large-enough N that the gap was invisible.

**The fix.** `libpopulation/stats.py` now computes the exact permutation-based p-value
(`_exact_spearman_p`/`_exact_spearman_d2_dist`, the latter `lru_cache`d since the null
distribution of `D2 = sum((i-pi(i))^2)` depends only on N) whenever `2 <= N <= 9` and
neither input has ties. Verified via the MATLAB MCP tool to match real MATLAB exactly at
N=8 and N=9 on hand-constructed rank permutations (`tests/test_population_plots.py::
test_corr_n_spearman_exact_p_matches_matlab_small_n`).

**Why N>=10 stays approximate.** Brute-force permutation enumeration (10! = 3,628,800)
took ~19s in this port's own testing and — critically — still didn't match MATLAB's N=10
output, confirming MATLAB itself switches away from true-exact computation exactly at
N=10. Reproducing whatever it switches *to* would need the real published algorithm and
its coefficients, not a from-memory reimplementation risking a confidently-wrong result.

**Empirical characterization** (`python_porting/corr_n_investigation.py`, this section's
own source): 100 random simulations per N, for every N from 4 to 20 (1700 total), each
comparing MATLAB's real `corr()` output against this port's `corr_n` on the *identical*
`(x, y)` data (generated once in MATLAB via `rng(42)`, exported to
`python_porting/corr_n_sim_data.mat`, loaded and recomputed on the Python side).

| N | max &#124;r diff&#124; | max &#124;p diff&#124; | mean &#124;p diff&#124; |
|---|---|---|---|
| 4  | 1.1e-16 | 0.0000 | 0.0000 |
| 5  | 0.0e+00 | 0.0000 | 0.0000 |
| 6  | 2.2e-16 | 0.0000 | 0.0000 |
| 7  | 3.3e-16 | 0.0000 | 0.0000 |
| 8  | 2.2e-16 | 0.0000 | 0.0000 |
| 9  | 1.1e-16 | 0.0000 | 0.0000 |
| 10 | 2.2e-16 | 0.0133 | 0.0060 |
| 11 | 3.3e-16 | 0.0104 | 0.0040 |
| 12 | 3.3e-16 | 0.0084 | 0.0032 |
| 13 | 2.2e-16 | 0.0070 | 0.0024 |
| 14 | 1.1e-16 | 0.0059 | 0.0020 |
| 15 | 2.2e-16 | 0.0050 | 0.0013 |
| 16 | 2.2e-16 | 0.0043 | 0.0014 |
| 17 | 0.0e+00 | 0.0036 | 0.0013 |
| 18 | 2.2e-16 | 0.0032 | 0.0013 |
| 19 | 2.2e-16 | 0.0027 | 0.0011 |
| 20 | 1.7e-16 | 0.0024 | 0.0011 |

The correlation coefficient `r` itself matches to floating-point precision at every N
(both sides compute the same rank correlation) — only the p-value differs, and only for
N>=10. The gap is largest right at N=10 (~0.01-0.03 in the worst realistic case) and
decays roughly by half every few N as sample size grows, consistent with both methods
converging to the same large-N asymptotic limit.

![34-panel scatter: MATLAB vs. Python r and p, N=4-20, 100 sims each](python_porting/corr_n_r_p_comparison.png)

![p-value gap vs. N, with the N=4-9 exact-match range shaded](python_porting/corr_n_p_gap_trend.png)

**Files**: `python_porting/corr_n_investigation.py` (script — loads
`corr_n_sim_data.mat`, recomputes via `corr_n`, regenerates both figures above; the
MATLAB-side data-generation snippet is documented in the script's own header comment
since it's not itself a Python file), `python_porting/corr_n_sim_data.mat` (the 1700
`(x, y)` pairs plus MATLAB's own `r`/`p` for each, `rng(42)`-seeded for reproducibility),
`python_porting/corr_n_r_p_comparison.png`, `python_porting/corr_n_p_gap_trend.png`.

**Status**: fixed for N<=9 (exact match), open for N>=10 (bounded, characterized,
shrinking gap — see table above). If full N>=10 parity is ever needed, implement AS 89
from a real reference rather than reverse-engineering it further.
