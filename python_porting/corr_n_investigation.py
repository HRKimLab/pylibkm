# Empirical investigation of corr_n's Spearman p-value gap vs real MATLAB
# (libpopulation/stats.py) -- see LIBKM_MATLAB_PYTHON_DIFF.md, section 1.
#
# corr_n_sim_data.mat is generated once via the MATLAB MCP tool (not
# reproduced here -- it's a MATLAB-side artifact, not a Python script):
#
#   rng(42);
#   n_list = 4:20; n_sim = 100; max_n = max(n_list);
#   X = NaN(max_n, n_sim, numel(n_list)); Y = NaN(max_n, n_sim, numel(n_list));
#   R_matlab = NaN(n_sim, numel(n_list)); P_matlab = NaN(n_sim, numel(n_list));
#   for i_n = 1:numel(n_list)
#       n = n_list(i_n);
#       for i_s = 1:n_sim
#           x = randn(n,1); y = randn(n,1);
#           X(1:n, i_s, i_n) = x; Y(1:n, i_s, i_n) = y;
#           [r, p] = corr(x, y, 'type', 'Spearman');
#           R_matlab(i_s, i_n) = r; P_matlab(i_s, i_n) = p;
#       end
#   end
#   save('corr_n_sim_data.mat', 'X', 'Y', 'R_matlab', 'P_matlab', 'n_list', 'n_sim');
#
# This script loads that file, recomputes r/p via this project's corr_n on
# the identical (X, Y) pairs, and produces both figures referenced in
# LIBKM_MATLAB_PYTHON_DIFF.md: the 34-panel (17 N-values x r/p) scatter
# grid, and the p-value-gap-vs-N trend summary.
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat

from libpopulation.stats import corr_n

HERE = Path(__file__).parent
DATA_PATH = HERE / "corr_n_sim_data.mat"


def load_data():
    data = loadmat(str(DATA_PATH))
    return (
        data["X"], data["Y"], data["R_matlab"], data["P_matlab"],
        data["n_list"].ravel(), int(data["n_sim"].ravel()[0]),
    )


def compute_python_rp(X, Y, n_list, n_sim):
    n_nvals = len(n_list)
    R_python = np.full((n_sim, n_nvals), np.nan)
    P_python = np.full((n_sim, n_nvals), np.nan)
    for i_n, n in enumerate(n_list):
        for i_s in range(n_sim):
            x = X[:n, i_s, i_n]
            y = Y[:n, i_s, i_n]
            r, p, _ = corr_n(x, y, method="spearman")
            R_python[i_s, i_n] = r
            P_python[i_s, i_n] = p
    return R_python, P_python


def make_panel_grid(X, Y, R_matlab, P_matlab, R_python, P_python, n_list):
    n_nvals = len(n_list)
    fig, axes = plt.subplots(n_nvals, 2, figsize=(9, 3.1 * n_nvals))
    for i_n, n in enumerate(n_list):
        ax_r, ax_p = axes[i_n, 0], axes[i_n, 1]
        rm, rp = R_matlab[:, i_n], R_python[:, i_n]
        pm, pp = P_matlab[:, i_n], P_python[:, i_n]

        ax_r.scatter(rm, rp, s=10, alpha=0.6)
        lim_r = (-1.05, 1.05)
        ax_r.plot(lim_r, lim_r, "k--", linewidth=0.8)
        ax_r.set_xlim(lim_r)
        ax_r.set_ylim(lim_r)
        ax_r.set_title(f"N={n}  r  (max|diff|={np.nanmax(np.abs(rm - rp)):.2e})", fontsize=9)
        ax_r.set_xlabel("MATLAB r")
        ax_r.set_ylabel("Python r")

        ax_p.scatter(pm, pp, s=10, alpha=0.6, color="tab:orange")
        lim_p = (-0.05, 1.05)
        ax_p.plot(lim_p, lim_p, "k--", linewidth=0.8)
        ax_p.set_xlim(lim_p)
        ax_p.set_ylim(lim_p)
        tag = "exact range" if n <= 9 else "approx range"
        ax_p.set_title(f"N={n}  p  ({tag}, max|diff|={np.nanmax(np.abs(pm - pp)):.3f})", fontsize=9)
        ax_p.set_xlabel("MATLAB p")
        ax_p.set_ylabel("Python p")

    fig.tight_layout()
    return fig


def make_trend_plot(P_matlab, P_python, n_list):
    max_diffs = np.nanmax(np.abs(P_matlab - P_python), axis=0)
    mean_diffs = np.nanmean(np.abs(P_matlab - P_python), axis=0)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    ax.plot(n_list, max_diffs, "o-", label="max |p_matlab - p_python|", color="tab:red")
    ax.plot(n_list, mean_diffs, "s-", label="mean |p_matlab - p_python|", color="tab:orange")
    ax.axvspan(4, 9.5, color="tab:green", alpha=0.12, label="exact range (fixed)")
    ax.axvline(9.5, color="gray", linestyle=":", linewidth=1)
    ax.set_xlabel("N (sample size)")
    ax.set_ylabel("|p-value difference|")
    ax.set_title("corr_n Spearman p-value gap vs MATLAB, by N (100 sims/N)")
    ax.legend()
    ax.set_xticks(n_list)
    fig.tight_layout()
    return fig


def main():
    X, Y, R_matlab, P_matlab, n_list, n_sim = load_data()
    R_python, P_python = compute_python_rp(X, Y, n_list, n_sim)

    print("max |r_matlab - r_python| across all sims:", np.nanmax(np.abs(R_matlab - R_python)))
    print("\nN  | max|r diff| | max|p diff| | mean|p diff|")
    for i_n, n in enumerate(n_list):
        rd = np.nanmax(np.abs(R_matlab[:, i_n] - R_python[:, i_n]))
        pd_ = np.abs(P_matlab[:, i_n] - P_python[:, i_n])
        print(f"{n:3d} | {rd:.2e}     | {np.nanmax(pd_):.4f}     | {np.nanmean(pd_):.4f}")

    fig1 = make_panel_grid(X, Y, R_matlab, P_matlab, R_python, P_python, n_list)
    fig1.savefig(HERE / "corr_n_r_p_comparison.png", dpi=130)

    fig2 = make_trend_plot(P_matlab, P_python, n_list)
    fig2.savefig(HERE / "corr_n_p_gap_trend.png", dpi=140)

    print("\nsaved corr_n_r_p_comparison.png and corr_n_p_gap_trend.png to", HERE)


if __name__ == "__main__":
    main()
