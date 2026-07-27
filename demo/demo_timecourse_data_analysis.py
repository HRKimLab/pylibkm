"""Port of libtimeseries/demo_timecourse_data_analysis.m.

Part 1 (single-session analysis) -- the plot_timecourse-focused cells,
including the asave_psth/reload/plot_barpair/plot_barpair_grp tail (cases
06b, 13b-13d -- previously deferred, now ported alongside libpopulation's
plot_barpair/plot_barpair_grp; `split_axes.m` itself is simplified away,
see case 06b's comment). Part 2 (multi-session/population plotting) --
the plot_mpsths/plot_mpsth_xneuron cells, against the real
GCaMP_TrialOn.mat dataset.

Skipped per CLAUDE.md scope decisions: the tb_cond-table grouping cell in
Part 1 (functionally identical to the preceding vector-grp cell), and
Parts 3-4 (table-driven batch loading, large-scale neuron PSTHs --
separate subsystems, deferred to a future porting round).

Run: python demo/demo_timecourse_data_analysis.py
Produces demo/output/py_NN_*.png for visual comparison against MATLAB.
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from scipy.io import loadmat

from libpopulation.plotting import plot_barpair, plot_barpair_grp
from libtimeseries.plot_timecourse import plot_timecourse
from libtimeseries.population import plot_mpsth_xneuron, plot_mpsths
from libtimeseries.psth_io import dict_to_psth, load_psth, save_psth
from libtimeseries.rate import conv2rate

ROOT = Path(__file__).parent
OUTDIR = ROOT / "output"
OUTDIR.mkdir(exist_ok=True)

SAMPLE_SESSION = r"Z:\km_lab\libkm\libtimeseries\sample_session.mat"
EVENT_FILE = ROOT / "data" / "sample_session_event.mat"
GCAMP_TRIALON = r"Z:\km_lab\libkm\libtimeseries\GCaMP_TrialOn.mat"
GCAMP_EVENTS_FILE = ROOT / "data" / "gcamp_trialon_events.mat"


def load_session():
    d = loadmat(SAMPLE_SESSION)
    ev = loadmat(EVENT_FILE)
    ms_time = d["ms_time"].ravel().astype(float)
    lick = d["lick"].ravel().astype(float)
    speed = d["speed"].ravel().astype(float)
    da_sensor = d["DAsensor"].ravel().astype(float)
    expcond = d["expcond"].ravel().astype(float)
    position = d["position"].ravel().astype(float)
    event = {
        "TRIAL_START_CD": ev["trial_start_cd"].ravel().astype(float),
        "VSTIM_ON_CD": ev["vstim_on_cd"].ravel().astype(float),
        "VSTIM_OFF_CD": ev["vstim_off_cd"].ravel().astype(float),
        "REWARD_CD": ev["reward_cd"].ravel().astype(float),
        "TRIAL_END_CD": ev["trial_end_cd"].ravel().astype(float),
    }
    return ms_time, lick, speed, da_sensor, expcond, position, event


def load_gcamp_population():
    """Load GCaMP_TrialOn.mat's 8 psths, attaching Psth.event from the
    one-time MATLAB-side sidecar export (gcamp_trialon_events.mat) --
    real psth.event fields are MATLAB `table` objects, opaque to scipy
    (confirmed: comes back as a MatlabOpaque, not real data), so
    dict_to_psth alone would leave Psth.event as None for every psth.
    """
    from scipy.io.matlab import mat_struct

    raw = load_psth(GCAMP_TRIALON)
    psths = {name: dict_to_psth(d) for name, d in raw.items()}

    from scipy.io import loadmat as _loadmat

    ev_raw = _loadmat(str(GCAMP_EVENTS_FILE), squeeze_me=True, struct_as_record=False)
    for name, p in psths.items():
        entry = ev_raw.get(name)
        if not isinstance(entry, mat_struct):
            continue
        columns = list(np.atleast_1d(entry.columns))
        values = np.atleast_2d(entry.values)
        p.event = {col: values[:, i] for i, col in enumerate(columns)}

    return psths


def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(OUTDIR / f"py_{name}.png", dpi=100)
    plt.close(fig)


def main():
    ms_time, lick, speed, da_sensor, expcond, position, event = load_session()
    reward = event["REWARD_CD"]
    vstim_on = event["VSTIM_ON_CD"]
    trial_start = event["TRIAL_START_CD"]
    trial_end = event["TRIAL_END_CD"]

    # -- 00: raw session data (context, not a plot_timecourse call) --
    fig, ax = plt.subplots(figsize=(10, 3))
    ax.plot(ms_time, speed, label="Speed")
    ax.plot(ms_time, da_sensor, label="DASensor")
    yl = ax.get_ylim()
    ax.plot(lick, np.full(lick.size, yl[1] * 0.9), "r.", label="lick", markersize=2)
    ax.legend()
    ax.set_title("an example single-session data")
    savefig(fig, "00_raw_session")

    # -- 01: timestamp, fixed window --
    res = plot_timecourse("timestamp", lick, reward, -5000, 4000)
    res.axes[0].set_title("lick aligned by Reward")
    res.axes[1].set_ylabel("lick rate (licks/s)")
    savefig(res.axes[0].figure, "01_timestamp_fixed")

    # -- 02: timestamp, variable (per-trial) window --
    res = plot_timecourse("timestamp", lick, reward, trial_start, trial_end)
    res.axes[0].set_title("Using variable time window")
    res.axes[1].set_ylabel("lick rate (licks/s)")
    savefig(res.axes[0].figure, "02_timestamp_variable")

    # -- 03: stream, fixed window --
    res = plot_timecourse("stream", speed, reward, -5000, 4000)
    res.axes[0].set_title("Continuous data")
    res.axes[1].set_ylabel("Running speed (cm/s)")
    savefig(res.axes[0].figure, "03_stream_fixed")

    # -- 04: stream, grp-sorted, variable window, test_diff --
    # real MATLAB's own comment: gray squares = significantly different
    # between groups (pDiff), colored squares = significantly different
    # from baseline (pBaseDiff) -- see compute_avggrp.m's test_diff
    # (now ported, see CLAUDE.md) and plot_psma.m's sig-mark overlay.
    res = plot_timecourse("stream", da_sensor, vstim_on, -2000, reward + 3000, expcond, test_diff=True)
    res.axes[0].set_title("Sorted by exp. condition (speed)")
    res.axes[1].set_ylabel("Response (z-score)")
    res.axes[1].set_title("test stats")
    savefig(res.axes[0].figure, "04_stream_grp_sorted")
    psth_for_quant = res.psth  # reused below (case 13)

    # -- 05: event overlay + custom cmap --
    cmap = plt.get_cmap("copper")(np.linspace(0, 1, 3))
    res = plot_timecourse(
        "stream",
        speed,
        reward,
        trial_start,
        trial_end,
        expcond,
        event=np.column_stack([vstim_on, trial_end]),
        event_header=["VStimOn", "TrialEnd"],
        cmap=cmap,
    )
    res.axes[0].set_title("Change colormap + event overlay")
    savefig(res.axes[0].figure, "05_event_overlay_cmap")

    # -- 06: two-column grp (secondary sort by another variable) --
    grp2 = np.column_stack([expcond, vstim_on - reward])
    res = plot_timecourse(
        "stream", speed, reward, trial_start, trial_end, grp2,
        event=vstim_on, event_header=["VStimOn"],
    )
    res.axes[0].set_title("Sort by another variable")
    savefig(res.axes[0].figure, "06_multicol_grp_sort")

    # -- 06b: asave_psth/load_psth round-trip, then plot_psma on the reload --
    # matches the MATLAB demo's `asave_psth(...); d = load(...); plot_psma(d.m0s1r1, ...)`
    # cell -- previously deferred (CLAUDE.md's "asave_psth/reload/
    # plot_barpair*/split_axes tail of Part 1"). MATLAB additionally wraps
    # this in `split_axes(gca, 1, 2)`, a purely cosmetic libutil subplot-
    # position-splitter whose own return value isn't even used by this
    # cell -- not reproduced pixel-for-pixel, same simplification precedent
    # as `mark_group_on_plot.m`'s linked-overlay-axes machinery.
    from libtimeseries.plot_timecourse import plot_psma

    psth_path = OUTDIR / "sample_psth.mat"
    save_psth(psth_path, res.psth, "m0s1r1")
    d = {name: dict_to_psth(p) for name, p in load_psth(psth_path).items()}
    fig, ax = plt.subplots()
    plot_psma(d["m0s1r1"], event_header="VStimOn", ax=ax)
    ax.set_title("Plot loaded PSTH")
    savefig(fig, "06b_saved_psth_reload")

    # -- 07: median-split grp via conv2rate --
    avg_speed_tr = conv2rate("stream", speed, trial_start, trial_end)
    median_speed = np.median(avg_speed_tr)
    grp_median = (avg_speed_tr < median_speed).astype(float)
    res = plot_timecourse("stream", speed, reward, trial_start, trial_end, grp_median)
    res.axes[0].set_title("Sort by median speed")
    savefig(res.axes[0].figure, "07_median_split_grp")

    # -- 08/09: win_len comparison (200ms vs 30ms), grp with NaN-excluded trials --
    ab = reward.copy()
    ab[grp_median == 0] = np.nan
    res = plot_timecourse("timestamp", lick, ab, -3000, 3000, expcond, win_len=200)
    res.axes[0].set_title("win_len=200ms")
    savefig(res.axes[0].figure, "08_winlen_200")

    res = plot_timecourse("timestamp", lick, ab, -3000, 3000, expcond, win_len=30)
    res.axes[0].set_title("win_len=30ms")
    savefig(res.axes[0].figure, "09_winlen_30")

    # -- 10: errbar_type='none' --
    res = plot_timecourse("stream", da_sensor, ab, -3000, 3000, expcond, errbar_type="none")
    res.axes[0].set_title("errbar_type=none")
    savefig(res.axes[0].figure, "10_errbar_none")

    # -- 11: adjust_clim=10 --
    res = plot_timecourse("stream", da_sensor, ab, -3000, 3000, expcond, adjust_clim=10)
    res.axes[0].set_title("adjust_clim=10")
    savefig(res.axes[0].figure, "11_adjust_clim")

    # -- 12: plot_type='none' (compute only), then plot_psma separately --
    from libtimeseries.plot_timecourse import plot_psma

    res = plot_timecourse("stream", da_sensor, ab, -3000, 3000, expcond, plot_type="none")
    fig, ax = plt.subplots()
    plot_psma(res.psth, ax=ax)
    ax.set_title("plot_type=none, then plot_psma")
    savefig(fig, "12_plot_type_none")

    # -- 13: quant_win + shade_plot --
    res = plot_timecourse(
        "stream", da_sensor, reward, -3000, 3000, expcond, quant_win=[[-2, -1], [0, 1]]
    )
    res.axes[0].set_title("quant_win")
    savefig(res.axes[0].figure, "13_quant_win")
    quant_res = res.quant_res  # reused below (cases 13b-13d)

    # -- 13b: plot_barpair on the pooled (unsorted-by-condition) quant_res --
    fig, ax = plt.subplots()
    plot_barpair(quant_res, ax=ax)
    ax.set_xticks([1, 2])
    ax.set_xticklabels(["preRew", "postRew"])
    ax.set_ylabel("DA (zscore)")
    savefig(fig, "13b_barpair_quant")

    # -- 13c: plot_barpair_grp, test_mode='withingrp' (pretty plot, no stats) --
    fig, ax = plt.subplots()
    plot_barpair_grp(quant_res, expcond, show_individual=False, test_mode="withingrp", ax=ax)
    ax.set_ylabel("DA (zscore)")
    savefig(fig, "13c_barpair_grp_withingrp")

    # -- 13d: plot_barpair_grp, test_mode='allpairs' (all (window*grp) pairs tested) --
    fig, ax = plt.subplots()
    plot_barpair_grp(quant_res, expcond, show_individual=False, test_mode="allpairs", ax=ax)
    ax.set_ylabel("DA (zscore)")
    savefig(fig, "13d_barpair_grp_allpairs")

    # -- 14: numeric data_type (position covariate), test_diff --
    res = plot_timecourse(position, da_sensor, vstim_on, -2000, reward + 3000, expcond, test_diff=True)
    res.axes[0].set_title("f(dist)")
    savefig(res.axes[0].figure, "14_numeric_covariate")

    print(f"Wrote {len(list(OUTDIR.glob('py_*.png')))} figures to {OUTDIR}")


def main_part2():
    """Part 2: multi-session/population plotting against the real
    GCaMP_TrialOn.mat dataset (8 psths, n_grp=3)."""
    psths = load_gcamp_population()

    # -- p01: plot_mpsth_xneuron, one panel per psth --
    fig, axes, names, plist = plot_mpsth_xneuron(psths, event_header="RewOn")
    fig.suptitle("plot_mpsth_xneuron")
    savefig(fig, "p01_mpsth_xneuron")

    # -- p02: plot_mpsths, averaged line plot --
    fig, ax = plt.subplots()
    plot_mpsths(psths, event_header="RewOn", ax=ax)
    savefig(fig, "p02_mpsths_line")

    # -- p03: plot_mpsths, individual psths shown --
    fig, ax = plt.subplots()
    plot_mpsths(psths, individual_psths=True, event_header="RewOn", ax=ax)
    savefig(fig, "p03_mpsths_individual")

    # -- p04: plot_mpsths, color-coded image of individual psths --
    fig, ax = plt.subplots()
    plot_mpsths(psths, individual_psths=True, plot_type="image", event_header="RewOn", ax=ax)
    savefig(fig, "p04_mpsths_image")

    # -- p05: plot_mpsths, per-psth/per-group baseline subtraction --
    fig, ax = plt.subplots()
    plot_mpsths(psths, base_lim=[-1, 0], ax=ax)
    savefig(fig, "p05_mpsths_baselim")

    print(f"Wrote {len(list(OUTDIR.glob('py_p*.png')))} Part-2 figures to {OUTDIR}")


if __name__ == "__main__":
    main()
    main_part2()
