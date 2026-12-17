"""Port of libbigtable/demo_population_analysis_framework.m
(Z:\\km_lab\\libkm\\demo\\demo_population_analysis_framework.m): the
LoadPopulationData5Key load step (main_load_population_data) plus its
"task parameters and behaviors"/"neural responses" plotting cells
(main_plotting_cells), now that libpopulation's plot_bargrp/plot_scatter/
plotsqscatter/plot_barpair are ported too.

Run: python demo/demo_bigtable.py
Produces validation/demo/py_bt_*.png for visual comparison against MATLAB.
"""
import warnings
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from libbigtable.population_data import PopulationData, ResultSpec, load_population_data, read_cell_data_key, save_results
from libpopulation.plotting import plot_bargrp, plot_barpair, plot_scatter, plotsqscatter

ROOT = Path(__file__).parent
OUTDIR = ROOT.parent / "validation" / "demo"
OUTDIR.mkdir(exist_ok=True)

DEMO_ROOT = r"Z:\km_lab\libkm\demo\result"

MON_OF_INTEREST = [159, 209, 210, 211, 213, 214, 215, 217, 218, 219]

RESULTS = [
    ResultSpec(
        ext="ep2_",
        header=[
            "CELL", "Date", "sTime", "Protocol", "ParamMethod", "VStimType", "nTrial", "nCorr", "mDuration", "mITI",
            "nStimCond", "StimConds", "nRew", "nTarDist", "nVisGain", "mITIBreak", "nITIBreak", "FreeMoveDur",
        ],
        summary="exp_params.dat",
    ),
    ResultSpec(
        ext="beh_",
        header=(
            "CELL durTILick durITILick impLick antLick postLick impUnLick antUnLick postUnLick elapsed_time "
            "avgSpd_TI maxSpd_TI avgSpd_ITI maxSpd_ITI impSpd antSpd postSpd impUnSpd antUnSpd postUnSpd"
        ),
        summary="beh.dat",
    ),
    ResultSpec(
        ext="fr_",
        header=(
            "CELL VStim Cue500 CueOn_RewOn Rew500 ITI BefMoveOnTI AftMoveOnTI BefMoveOnITI AftMoveOnITI "
            "Cue2000 Rew2000 UnexpRew2000 BaseLine"
        ),
        summary="fr_norm.dat",
    ),
]


def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(OUTDIR / f"py_bt_{name}.png", dpi=100)
    plt.close(fig)


def main_load_population_data():
    """Mirrors demo_population_analysis_framework.m's load step: register
    exp_params.dat/beh.dat/fr_norm.dat across 10 mice, build the big aPD
    table. Same config that was verified against real MATLAB output in
    tests/libbigtable/test_bigtable.py."""
    session_of_interest = [list(range(1, 101))] * len(MON_OF_INTEREST)
    with warnings.catch_warnings():
        # real demo data has genuine duplicate-key rows (re-analysis
        # appended to the same .dat file) -- "last one wins" is documented,
        # intended behavior (see libbigtable/README.md), not a bug.
        warnings.simplefilter("ignore", UserWarning)
        pop = load_population_data(MON_OF_INTEREST, session_of_interest, RESULTS, analysis_root=DEMO_ROOT)

    print(f"aPD shape: {pop.apd.shape}  ({len(MON_OF_INTEREST)} mice, {len(pop.colname)} columns)")
    print(f"first 10 columns: {pop.colname[:10]}")
    print(f"last 5 columns:   {pop.colname[-5:]}")

    # behavior rows (eid=-1, uid=-1) vs. neuron rows -- same distinction
    # LoadPopulationData5Key.m's own bPDBehavior/bPDNeuron flags draw,
    # computed here directly from the returned array instead of a
    # separately-returned field (see CLAUDE.md -- kept minimal).
    is_behavior = (pop.apd[:, 3] == -1) & (pop.apd[:, 4] == -1)
    print(f"behavior-only rows: {is_behavior.sum()}, neuron rows: {(~is_behavior).sum()}")

    n_trial = pop.apd[:, pop.col["ep2_nTrial"]]
    print(f"ep2_nTrial: median={np.nanmedian(n_trial):.0f}, range=[{np.nanmin(n_trial):.0f}, {np.nanmax(n_trial):.0f}]")

    avg_spd = pop.apd[:, pop.col["beh_avgSpd_TI"]]
    print(f"beh_avgSpd_TI: median={np.nanmedian(avg_spd):.3f} cm/s (n={np.sum(~np.isnan(avg_spd))} non-NaN)")

    return pop


def main_plotting_cells(pop: PopulationData):
    """Mirrors demo_population_analysis_framework.m's "task parameters and
    behaviors"/"neural responses" plotting cells against the real aPD from
    main_load_population_data(). Numeric parity for these exact calls is
    checked in tests/libpopulation/test_population_plots.py (the *_real_data_matches_matlab
    tests); this is the paired visual comparison."""
    col = pop.col
    apd = pop.apd
    is_neuron = (apd[:, 3] == 0) & (apd[:, 4] == 1)

    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)

        fig, ax = plt.subplots()
        plot_bargrp(apd[:, col["ep2_nTrial"]], apd[:, 0], show_mc=0, ax=ax)
        ax.set_xlabel("Animal #")
        ax.set_ylabel("# of trials")
        savefig(fig, "p01_bargrp_ntrial")

        fig, ax = plt.subplots()
        plot_bargrp(apd[:, col["ep2_mDuration"]] / 1000, apd[:, 0], ax=ax)
        ax.set_xlabel("Animal #")
        ax.set_ylabel("trial duration (s)")
        savefig(fig, "p02_bargrp_duration")

        fig, ax = plt.subplots()
        plot_scatter(apd[:, col["beh_avgSpd_TI"]], apd[:, col["beh_antLick"]], apd[:, 0], ax=ax)
        ax.set_xlabel("Avg. speed (cm/s)")
        ax.set_ylabel("Ant. lick (lick/s)")
        savefig(fig, "p03_scatter_speed_lick")

        fig, ax = plt.subplots()
        plot_barpair(
            np.column_stack([apd[:, col["beh_impLick"]], apd[:, col["beh_antLick"]], apd[:, col["beh_postLick"]]]),
            ax=ax,
        )
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(["Baseline", "Ant. lick", "Post-rew lick"])
        ax.set_ylabel("Lick (lick/s)")
        savefig(fig, "p04_barpair_lick")

        fig, ax = plt.subplots()
        plot_barpair(
            np.column_stack(
                [apd[is_neuron, col["fr_Cue2000"]], apd[is_neuron, col["fr_Rew2000"]], apd[is_neuron, col["fr_UnexpRew2000"]]]
            ),
            ax=ax,
        )
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(["Trial start", "Exp. rew", "Unexp. rew"])
        ax.set_xlabel("Task events")
        ax.set_ylabel("DA (zscore)")
        savefig(fig, "p05_barpair_fr")

        fig, ax = plt.subplots()
        plotsqscatter(apd[is_neuron, col["fr_Rew2000"]], apd[is_neuron, col["fr_UnexpRew2000"]], ax=ax)
        ax.set_xlabel("DA, Exp rew (z)")
        ax.set_ylabel("DA, Unexp rew (z)")
        savefig(fig, "p06_sqscatter_fr")

        fig, ax = plt.subplots()
        plot_scatter(
            apd[is_neuron, col["beh_antLick"]],
            apd[is_neuron, col["fr_UnexpRew2000"]] - apd[is_neuron, col["fr_Rew2000"]],
            ax=ax,
        )
        ax.set_xlabel("Ant. lick (lick/s)")
        ax.set_ylabel("DA(z), Unexp rew - Exp rew")
        savefig(fig, "p07_scatter_diff")

    print(f"Wrote {len(list(OUTDIR.glob('py_bt_p*.png')))} plotting-cell figures to {OUTDIR}")


def main_save_load_roundtrip():
    """Mirrors libbigtable/README.md's two-step "store analysis results,
    then load a big table" workflow on synthetic data (save_results ->
    read_cell_data_key), since there's no per-session analysis routine to
    call StoreResults from in this demo."""
    fpath = OUTDIR / "demo_bigtable_roundtrip.dat"
    header = ["CELL", "MEAN_GROUP_1", "MEAN_GROUP_2", "SEM_GROUP_1", "SEM_GROUP_2", "P_DIFF"]
    save_results(fpath, "m281s18r1", header, np.array([[2.4, 5.2, 0.2, 0.3, 0.03]]), append=False)
    save_results(fpath, "m281s19r1", header, np.array([[1.1, 4.8, 0.4, 0.5, 0.12]]), append=True)

    data, nkey5, loaded_header = read_cell_data_key(fpath, header, 1, False)
    print(f"round-trip: wrote+read {data.shape[0]} rows to {fpath.name}")
    print(f"  header: {loaded_header}")
    print(f"  nkey5:\n{nkey5}")
    print(f"  data:\n{data}")


if __name__ == "__main__":
    pop = main_load_population_data()
    print()
    main_plotting_cells(pop)
    print()
    main_save_load_roundtrip()
