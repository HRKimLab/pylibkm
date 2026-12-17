"""Port of libpopulation/demo_population_analysis_functions.m.

Uses the same synthetic data the MATLAB demo generates (rng(0)-seeded --
the original isn't seeded), loaded from
tests/fixtures/ref_population_synthetic_input.mat (the exact same fixture
tests/libpopulation/test_population_plots.py validates against, generated via the
MATLAB MCP tool) so the Python and MATLAB reference renders below are
guaranteed to use identical inputs, not just the same generating code.

Run: python demo/demo_population_functions.py
Produces validation/demo/py_pf_*.png for visual comparison against MATLAB.
"""
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat

from libpopulation.grouping import cols2grp
from libpopulation.plotting import plot_bargrp, plot_barpair, plot_histgrp, plot_histsig, plot_scatter, plotsqscatter
from libpopulation.xy_plots import plot_xmyerr, plot_xmygrp, plot_xyerr, plot_xygrp

ROOT = Path(__file__).parent
OUTDIR = ROOT.parent / "validation" / "demo"
OUTDIR.mkdir(exist_ok=True)
FIXTURE = ROOT.parent / "tests" / "fixtures" / "ref_population_synthetic_input.mat"


def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(OUTDIR / f"py_pf_{name}.png", dpi=100)
    plt.close(fig)


def main():
    d = loadmat(FIXTURE, squeeze_me=True)
    x, y, grp = d["x"], d["y"], d["grp"]
    a, b, c = d["a"], d["b"], d["c"]
    v, g = d["v"], d["g"]
    x_rep, y_quad, grp_xy = d["x_rep"], d["y_quad"], d["grp_xy"]
    xt, my_data, grp_my = d["xt"], d["my_data"], d["grp_my"]

    rng = np.random.default_rng(0)

    # -- scatterplots and basic stats --
    fig, ax = plt.subplots()
    plot_scatter(x, y, ax=ax)
    savefig(fig, "01_scatter")

    fig, ax = plt.subplots()
    plotsqscatter(x, y, ax=ax)
    savefig(fig, "02_sqscatter")

    fig, ax = plt.subplots()
    plotsqscatter(x, y, grp, marker_size=3, ax=ax)
    savefig(fig, "03_sqscatter_grp")

    fig, ax = plt.subplots()
    plotsqscatter(x, y, grp, xl=(-2, 2), marker_size=3, ax=ax)
    savefig(fig, "04_sqscatter_xl")

    xn = x.copy()
    xn[0] = np.nan
    fig, ax = plt.subplots()
    plotsqscatter(xn, y, grp, marker_size=3, ax=ax)
    savefig(fig, "05_sqscatter_nan")

    fig, ax = plt.subplots()
    res = plotsqscatter(x, y, grp, regress_type="type1", marker_size=3, ax=ax)
    savefig(fig, "06_sqscatter_type1")
    print(f"type1 regression: r={res.r:.3f} p={res.p:.2e} N={res.n} slope={res.slope:.3f} intercept={res.intercept:.3f}")

    # -- histograms --
    fig, ax = plt.subplots()
    plot_histsig(a, np.abs(a) > 2, ax=ax)
    savefig(fig, "07_histsig")

    fig, ax = plt.subplots()
    plot_histgrp(a, grp, np.arange(-3, 3.25, 0.25), 0.5, ax=ax)
    savefig(fig, "08_histgrp")

    # -- bar plots with basic stats --
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        fig, ax = plt.subplots()
        plot_bargrp(v, g, show_mc=3, ax=ax, rng=rng)
        savefig(fig, "09_bargrp")

        fig, ax = plt.subplots()
        plot_barpair(np.column_stack([a, b]), np.column_stack([np.abs(a) > 2, np.abs(b) > 2.5]), ax=ax, rng=rng)
        savefig(fig, "10_barpair")

        fig, ax = plt.subplots()
        plot_barpair(
            np.column_stack([a, b]), np.column_stack([np.abs(a) > 2, np.abs(b) > 2.5]), y_ref=0, ax=ax, rng=rng
        )
        savefig(fig, "11_barpair_yref")

    # -- X-Y plots --
    fig, ax = plt.subplots()
    plot_xyerr(x_rep, y_quad, errbar_type="patch", ax=ax)
    savefig(fig, "12_xyerr")

    fig, ax = plt.subplots()
    plot_xygrp(x_rep, y_quad, grp_xy, ax=ax)
    savefig(fig, "13_xygrp")

    fig, ax = plt.subplots()
    plot_xmyerr(xt, my_data, errbar_type="patch", ax=ax)
    savefig(fig, "14_xmyerr")

    fig, ax = plt.subplots()
    plot_xmygrp(xt, my_data, grp_my, ax=ax)
    savefig(fig, "15_xmygrp")

    print(f"Wrote {len(list(OUTDIR.glob('py_pf_*.png')))} figures to {OUTDIR}")


if __name__ == "__main__":
    main()
