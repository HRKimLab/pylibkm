"""Port of libtimeseries/demo_timecourse_data_analysis.m.

Part 1 (single-session analysis) -- the plot_timecourse-focused cells,
including the asave_psth/reload/plot_barpair/plot_barpair_grp tail (cases
06b, 13b-13d -- previously deferred, now ported alongside libpopulation's
plot_barpair/plot_barpair_grp; `split_axes.m` itself is simplified away,
see case 06b's comment). Part 2 (multi-session/population plotting) --
the plot_mpsths/plot_mpsth_xneuron cells, against the real
GCaMP_TrialOn.mat dataset.

main_quiz33() ports the "answers to quiz 3.3" cell (offset copies of a
psth saved/reloaded, then plot_psma/plot_mpsths/plot_mpsth_xneuron).
main_part3() ports Part 3 (table-shaped dataset: load_tabular_dataset_info,
get_datanames, filter_psth*, plot_mpsths_table, filter_psth_group) against
the real example_dataset_table2 .tsv and pop_neuron_LocOnV.mat (its psth
`event` tables come from the sidecar demo/data/pop_neuron_locon_events.mat).
main_quantify() ports "quantify and population analysis" + "Perform
population analysis based on quantified data" (mpsths2rate, save_results,
plotsqscatter/plot_scatter/plot_histgrp/plot_barpair incl. test_type='par'/
plot_bargrp). main_part4() ports Part 4 (plot_mtimecourses, plot_neuron_psths
incl. n_per_plot=3, cluster_psths, serialize_psths).

Skipped: the tb_cond-table grouping cell in Part 1 (functionally identical
to the preceding vector-grp cell), and the last two cells of Part 4
(fig2pdf / figtag2fig / formatfig: MATLAB figure export and
publication-formatting tooling, not analysis; fig2pdf is commented out in
the MATLAB demo itself).

Run: python demo/demo_timecourse_data_analysis.py
Produces validation/demo/py_NN_*.png for visual comparison against MATLAB.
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
OUTDIR = ROOT.parent / "validation" / "demo"
OUTDIR.mkdir(exist_ok=True)

SAMPLE_SESSION = r"Z:\km_lab\libkm\libtimeseries\sample_session.mat"
EVENT_FILE = ROOT / "data" / "sample_session_event.mat"
GCAMP_TRIALON = r"Z:\km_lab\libkm\libtimeseries\GCaMP_TrialOn.mat"
GCAMP_EVENTS_FILE = ROOT / "data" / "gcamp_trialon_events.mat"
DATASET_TSV = r"Y:\NeuRLab\BatchFiles\example_dataset_table2 - sheet1.tsv"
POP_LOCONV = r"Z:\km_lab\libkm\libtimeseries\pop_neuron_LocOnV.mat"
POP_LOCONV_EVENTS_FILE = ROOT / "data" / "pop_neuron_locon_events.mat"
PROBE_RECORDING = r"Z:\km_lab\libkm\libtimeseries\probe_recording_sample.mat"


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


def _attach_events(psths, events_file):
    """Attach Psth.event from a one-time MATLAB sidecar export (per psth:
    struct with `columns`/`values`) -- real psth.event fields are MATLAB
    `table`s, opaque to scipy."""
    from scipy.io.matlab import mat_struct

    ev_raw = loadmat(str(events_file), squeeze_me=True, struct_as_record=False)
    for name, p in psths.items():
        entry = ev_raw.get(name)
        if not isinstance(entry, mat_struct):
            continue
        columns = list(np.atleast_1d(entry.columns))
        values = np.atleast_2d(entry.values)
        if values.shape[1] != len(columns):
            values = values.T
        p.event = {col: values[:, i] for i, col in enumerate(columns)}
    return psths


def load_pop_neuron_loconv():
    """pop_neuron_LocOnV.mat's 83 psths with events from the sidecar."""
    import warnings

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        raw = load_psth(POP_LOCONV)
        psths = {name: dict_to_psth(d) for name, d in raw.items()}
    return _attach_events(psths, POP_LOCONV_EVENTS_FILE)


def speed_psth_for_quiz(ms_time, speed, event, expcond):
    """Part 1's `[ax1, psth] = plot_timecourse('stream', speed, ...)` (case 06),
    the `psth` the quiz-3.3 and serialize_psths cells reuse."""
    reward = event["REWARD_CD"]
    res = plot_timecourse(
        "stream", speed, reward, event["TRIAL_START_CD"], event["TRIAL_END_CD"],
        np.column_stack([expcond, event["VSTIM_ON_CD"] - reward]),
        event=event["VSTIM_ON_CD"], event_header=["VStimOn"],
    )
    plt.close(res.axes[0].figure)
    return res.psth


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
    # MATLAB: `shade_plot(ax, [-1 0])` -- shows the quantification window on the first panel
    from libtimeseries.plot_timecourse import shade_plot

    shade_plot(ax, [-1, 0])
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


def main_quiz33():
    """'answers to quiz 3.3': save +0/+1/-1-offset copies of a psth (with
    trial data), reload, and plot them each / averaged / per panel."""
    import copy

    from libtimeseries.plot_timecourse import plot_psma

    ms_time, lick, speed, da_sensor, expcond, position, event = load_session()
    psth = speed_psth_for_quiz(ms_time, speed, event, expcond)

    fpath = OUTDIR / "sample_psth_t2t.mat"
    fpath.unlink(missing_ok=True)
    psth = copy.deepcopy(psth)
    save_psth(fpath, psth, "m0s1r1", save_raw=True)
    psth.mean = psth.mean + 1
    save_psth(fpath, psth, "m0s1r2", save_raw=True)
    psth.mean = psth.mean - 2
    save_psth(fpath, psth, "m0s1r3", save_raw=True)
    d1 = {name: dict_to_psth(p) for name, p in load_psth(fpath).items()}

    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), sharey=True)
    for ax, name in zip(axes, ["m0s1r1", "m0s1r2", "m0s1r3"]):
        plot_psma(d1[name], ax=ax)
        ax.set_title(name)
    savefig(fig, "q01_psma_offsets")

    fig, axes = plt.subplots(2, 1, figsize=(6, 7))
    plot_mpsths(d1, ax=axes[0])
    plot_mpsths(d1, individual_psths=True, ax=axes[1])
    savefig(fig, "q02_mpsths_offsets")

    fig, _axes, _names, _plist = plot_mpsth_xneuron(d1)
    savefig(fig, "q03_xneuron_offsets")
    return psth


def main_part3():
    """Part 3: analyze a dataset organized in a table (# animals x # protocols)."""
    from libbigtable.tabular_dataset import get_datanames, load_tabular_dataset_info
    from libtimeseries.population import filter_psth, plot_mpsths_table
    from libtimeseries.psth_ops import filter_psth_by_cond, filter_psth_by_n, filter_psth_group

    t_d = load_tabular_dataset_info(DATASET_TSV)
    dnames_lastday, _, _ = get_datanames(t_d, "VR_LASTDAY")
    print("VR_LASTDAY:", dnames_lastday)

    all_neuron_loconv = load_pop_neuron_loconv()

    fig, ax = plt.subplots()
    lastday, _ = filter_psth(all_neuron_loconv, dnames_lastday)
    plot_mpsths(lastday, event_header="RewOn", ax=ax)
    savefig(fig, "t01_lastday")

    filtered = filter_psth_by_n(all_neuron_loconv, n_grp=4)
    filtered = filter_psth_by_cond(filtered, name="yTp")
    print(f"filter_psth_by_n/by_cond: {len(filtered)} psths")
    fig, ax = plt.subplots()
    plot_mpsths(filtered, ax=ax)
    savefig(fig, "t02_filter_n_cond")

    figs = plot_mpsths_table(t_d, ["VR_LASTDAY", "VR_ONE_TP2", "VR_SPD2"], all_neuron_loconv, event_header="RewOn")
    fig0 = figs[0] if isinstance(figs, (list, tuple)) else plt.gcf()
    savefig(fig0 if hasattr(fig0, "savefig") else plt.gcf(), "t03_mpsths_table")

    spd_psths, _ = filter_psth(all_neuron_loconv, get_datanames(t_d, "VR_SPD2")[0])
    fpg = filter_psth_group(spd_psths, np.array([1, 1, 0], dtype=bool))
    fig, ax = plt.subplots()
    plot_mpsths(fpg, ax=ax)
    savefig(fig, "t04_filter_group")


def main_quantify():
    """'Quantify results' + 'Perform population analysis based on quantified data'."""
    from libbigtable.population_data import read_cell_data_key, save_results
    from libpopulation.grouping import cols2grp
    from libpopulation.plotting import plot_bargrp, plot_histgrp, plot_scatter, plotsqscatter
    from libtimeseries.psth2rate import mpsths2rate

    d = load_gcamp_population()
    da_bef_rew = mpsths2rate(d, "RewOn", [-1, 0])
    print("DA_bef_rew:\n", np.round(da_bef_rew, 4))

    fig, ax = plt.subplots()
    plot_barpair(da_bef_rew, ax=ax)
    ax.set_title("DA bef. rew\n" + ax.get_title())
    savefig(fig, "u01_barpair_dabefrew")

    summary = OUTDIR / "sample_data_summary2.dat"
    summary.unlink(missing_ok=True)
    save_results(summary, list(d.keys()), ["CELL", "V1", "V2", "V3"], da_bef_rew)
    tb, _nkey, _hdr = read_cell_data_key(summary, ["CELL", "V1", "V2", "V3"])
    v1, v2, v3 = tb[:, 0], tb[:, 1], tb[:, 2]

    rng = np.random.default_rng(0)
    fig, axes = plt.subplots(3, 3, figsize=(13, 12))
    axes = axes.ravel()  # this setfig(3,3) grid fills row by row (checked against MATLAB's render)
    plotsqscatter(v1, v2, ax=axes[0])
    plot_scatter(v2, v3, ax=axes[1])
    val, grp = cols2grp(np.column_stack([v1, v2]), [1, 2])
    plot_histgrp(val, grp, ax=axes[2])
    plot_histgrp(v1 - v2, None, np.arange(-1, 1.0001, 0.2), 0, ax=axes[3])
    plot_barpair(np.column_stack([v1, v2, v3]), ax=axes[4], rng=rng)
    # MATLAB: plot_barpair([tb.V1 tb.V2 tb.V3], [], 0, 'test_type','par') -- 3rd arg is y_ref
    plot_barpair(np.column_stack([v1, v2, v3]), None, 0, test_type="par", ax=axes[5], rng=rng)
    vals, grp3 = cols2grp(np.column_stack([v1, v2, v3]), [1, 2, 3])
    plot_bargrp(vals, grp3, ax=axes[6], rng=rng)
    plot_bargrp(vals, grp3, yl_sigstar=[2, 4], ax=axes[7], rng=rng)  # no-op in MATLAB too
    axes[8].axis("off")
    fig.suptitle("population analysis")
    savefig(fig, "u02_population_analysis")
    return da_bef_rew


def main_part4(psth=None):
    """Part 4: plot_mtimecourses, plot_neuron_psths (incl. n_per_plot=3),
    cluster_psths, serialize_psths."""
    from libtimeseries.plot_timecourse import plot_mtimecourses, plot_neuron_psths, plot_psma
    from libtimeseries.psth_ops import serialize_psths
    from libtimeseries.statespace import cluster_psths

    ms_time, lick, speed, da_sensor, expcond, position, event = load_session()
    axes, _psths = plot_mtimecourses(
        ms_time, event["REWARD_CD"], event["TRIAL_START_CD"], event["TRIAL_END_CD"], expcond,
        lick, speed, da_sensor, n_row=3, y_labels=["Lick", "Speed", "DA"], titles=["Lick", "Speed", "DA"],
    )
    savefig(axes[0, 0].figure, "v01_mtimecourses")

    dp = loadmat(PROBE_RECORDING, squeeze_me=True)
    c_spikes = [np.atleast_1d(np.asarray(c, dtype=float)).ravel() for c in dp["cSpikes"]]
    trial_start = np.asarray(dp["trial_start"], dtype=float).ravel()
    rew_on = np.asarray(dp["rew_on"], dtype=float).ravel()

    for tag, n_per_plot in (("v02_neuron_psths", 1), ("v03_neuron_psths_per3", 3)):
        before = set(plt.get_fignums())
        _ax, avg_psths, _pop = plot_neuron_psths(
            "timestamp", c_spikes, trial_start, -2000, 10000, None,
            n_row=2, n_col=3, event=rew_on, event_header="RewOn", n_per_plot=n_per_plot,
        )
        for i, num in enumerate(sorted(set(plt.get_fignums()) - before)):
            savefig(plt.figure(num), f"{tag}_{i + 1}")

    res = cluster_psths(avg_psths.rate_rsp, test_diff=0)
    savefig(res.fig_dimred, "v04_cluster_dimred")
    savefig(res.fig_kmeans, "v04_cluster_kmeans")

    if psth is None:
        psth = speed_psth_for_quiz(ms_time, speed, event, expcond)
    sr_psth, s_border = serialize_psths(psth, -14, 3)
    fig, ax = plt.subplots()
    plot_psma(sr_psth, ax=ax)
    for b in np.atleast_1d(s_border):
        ax.axvline(b, color="k", linestyle=":", linewidth=0.5)
    ax.set_title("serialized PSTH")
    savefig(fig, "v05_serialized")
    print("serialize_psths borders:", s_border, "mean shape:", np.shape(sr_psth.mean))


if __name__ == "__main__":
    main()
    main_part2()
    quiz_psth = main_quiz33()
    main_part3()
    main_quantify()
    main_part4(quiz_psth)
