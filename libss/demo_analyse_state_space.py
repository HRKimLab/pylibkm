"""Port of libss/demo_analyse_state_space.m
(Z:\\km_lab\\libkm\\libss\\demo_analyse_state_space.m) in full, all 4 cells:

1. `main_load_data`/`main_analyze`/`main_dim_reduction_trajectory`
   (real lines 1-59): the real Motion Parallax data-loading and
   state-space-analysis workflow. First real caller found for
   psth2ss/analyze_state_space_orig/analyze_state_space_tnc (see
   CLAUDE.md's libss Scope entry) -- tests/libss/test_statespace_libss.py
   validates those three numerically against a live MATLAB run of this
   exact script; this demo is the paired visual comparison.
2. `main_synthetic_sine_wave` (real lines ~61-88): a standalone synthetic
   sine/cosine dataset, unrelated to Motion Parallax data -- exercises
   `plot_timecourse_md` (already ported and validated elsewhere), not
   psth2ss/analyze_state_space*.
3. `main_probe_recording` (real final cell): loads the real
   `probe_recording_sample.mat` fixture and exercises
   `plot_neuron_psths`/`cluster_psths`/`psth2ss` on real single-session
   multi-unit spike data -- see those functions' own docstrings
   (`plot_timecourse.py`/`statespace.py`) for what's scoped out of each.
   Real MATLAB's own final line, `psth2ss(avg_psths)`, is corrected here
   to `psth2ss(pop_psths)` -- see `main_probe_recording`'s docstring for
   why the real line as written can't be what was intended. This cell's
   `plot_neuron_psths`/`cluster_psths` real MATLAB call used to crash
   (a real, pre-existing `nanstd`/`compute_avggrp.m` bug) until the user
   fixed it in the real MATLAB source -- now validated exactly, same as
   cell 1 (see `tests/libss/test_statespace_libss.py`).

Requires read access to Y:\\NeuRLab\\Analysis\\100001\\ and \\100002\\ (Motion
Parallax) and Z:\\km_lab\\libkm\\libtimeseries\\probe_recording_sample.mat --
each cell skips gracefully with a clear message if its own data isn't
reachable.

Lives in `libss/` (not `demo/`, unlike every other demo/*.py file in this
project) specifically to mirror where the real file lives in MATLAB --
`Z:\\km_lab\\libkm\\libss\\demo_analyse_state_space.m` sits inside `libss/`
itself, not in `Z:\\km_lab\\libkm\\demo\\` alongside the other real demo
scripts this project's own `demo/` ports. `libss`'s actual library code
was folded into `libtimeseries/statespace.py`/`plotting.py` rather than
becoming its own top-level package (see CLAUDE.md) -- this file is the
one exception, kept at the real file's own real location so the 1:1
correspondence to the MATLAB source is unambiguous at a glance.

Run: python libss/demo_analyse_state_space.py
Produces validation/demo/py_ss_*.png for visual comparison against MATLAB
(same shared output directory every other demo/*.py file writes to).
"""
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from libtimeseries.colors import get_parula_cmap
from libtimeseries.plot_timecourse import plot_neuron_psths
from libtimeseries.plotting import plot3_tcn
from libtimeseries.psth_io import dict_to_psth, load_psth_fpaths
from libtimeseries.statespace import (
    analyze_state_space,
    analyze_state_space_orig,
    analyze_state_space_tnc,
    cluster_psths,
    psth2ss,
)
from libtimeseries.timecourse import plot_timecourse_md

PROBE_RECORDING_FPATH = Path(r"Z:\km_lab\libkm\libtimeseries\probe_recording_sample.mat")

OUTDIR = Path(__file__).parent.parent / "validation" / "demo"
OUTDIR.mkdir(exist_ok=True)

DATA_ROOT = Path(r"Y:\NeuRLab\Analysis")
SUBJECTS = [100001, 100002]
MP_TYPES = [0, 2]
PHASES = [0, 180]
# The real conditions this data is filtered down to: -9999 (no stimulus)
# plus depths -2:0.5:2, matching demo_analyse_state_space.m's own
# `all(x.ginfo.unq_grp == [-9999 -2:0.5:2]')` check exactly.
EXPECTED_UNQ_GRP = np.array([-9999.0] + list(np.arange(-2, 2.001, 0.5)))


def savefig(fig, name):
    fig.tight_layout()
    fig.savefig(OUTDIR / f"py_ss_{name}.png", dpi=100)
    plt.close(fig)


def _load_psth_family(mp_type: int, phase: int) -> dict:
    """Mirrors the real script's per-(mp_type, phase) load + filter:
    `load_psth_files(fname, subjects, ...)` then
    `filter_psth_by_n(dt, 'n_grp', 10)` then the inline
    `ginfo.unq_grp`-equality check. `load_psth_files.m`'s own path
    resolution is lab-network infrastructure (out of scope, see
    CLAUDE.md) -- loads the 2 raw per-subject files directly instead via
    `load_psth_fpaths`. `filter_psth_by_n.m` itself isn't ported either
    (same Scope note) -- its one real use here (`n_grp>=10`) is just a
    row-count check on `psth.mean`, replicated inline rather than as a
    general-purpose port.
    """
    fname = f"MotionParallaxFix_t{mp_type}_psth_phase{phase}_w80.mat"
    fpaths = [str(DATA_ROOT / str(s) / fname) for s in SUBJECTS]
    raw = load_psth_fpaths(fpaths)
    psths = {name: dict_to_psth(d) for name, d in raw.items()}

    kept = {}
    n_removed = 0
    for name, p in psths.items():
        if p.mean.shape[0] < 10:
            n_removed += 1
            continue
        if p.ginfo is None or not np.allclose(np.sort(p.ginfo.get("unq_grp", [])), np.sort(EXPECTED_UNQ_GRP)):
            n_removed += 1
            continue
        kept[name] = p

    print(f"  mp{mp_type} phase{phase}: {len(kept)} psths kept, {n_removed} removed with different conditions")
    return kept


def main_load_data() -> dict:
    """Mirrors the real script's data-loading loop over all 4
    (mp_type, phase) combinations -- `cPSTH{iMP, iP}` becomes
    `cpsth[(mp_type, phase)]` here (no MATLAB-cell-array-by-position
    equivalent needed, a dict keyed by the actual values is clearer)."""
    if not all((DATA_ROOT / str(s) / f"MotionParallaxFix_t0_psth_phase0_w80.mat").exists() for s in SUBJECTS):
        print(f"Motion Parallax data not found under {DATA_ROOT} -- skipping.")
        return {}

    cpsth = {}
    for mp_type in MP_TYPES:
        for phase in PHASES:
            cpsth[(mp_type, phase)] = _load_psth_family(mp_type, phase)
    return cpsth


def main_analyze(cpsth: dict):
    """Mirrors the real script's psth2ss + analyze_state_space(_orig/_tnc)
    calls on mp_type=0's two phases, plus the phase0+phase180-combined
    analysis (`ss_MP`/`TCN_MP`/`cMP`/`cCond`)."""
    if not cpsth:
        return None

    ss_mp0, tcn_mp0, c_mp0 = psth2ss(cpsth[(0, 0)])
    ss_mp180, tcn_mp180, c_mp180 = psth2ss(cpsth[(0, 180)])
    print(f"ss_MP0 shape: {ss_mp0.shape}, TCN_MP0 shape: {tcn_mp0.shape}")

    n_grp = tcn_mp0.shape[1]
    grp_label = [f"G{i + 1}" for i in range(n_grp)]

    res = analyze_state_space(tcn_mp0, grp_label=grp_label)
    print(f"analyze_state_space: pca_explained[:5] = {np.round(res.pca_explained[:5], 2)}")

    res_orig = analyze_state_space_orig(tcn_mp0)
    print(f"analyze_state_space_orig: ss_rsp shape {res_orig.ss_rsp.shape}, mean {res_orig.ss_rsp.mean():.2e}")

    fig, (ax_img, ax_var) = plt.subplots(1, 2, figsize=(9, 4))
    ax_img.imshow(res_orig.ss_rsp, aspect="auto", cmap=get_parula_cmap())
    ax_img.set_xlabel("Neuron")
    ax_img.set_ylabel("Time (tick)")
    ax_img.set_title(f"{res_orig.ss_rsp.shape[0]} timepoints * {res_orig.ss_rsp.shape[1]} neurons")
    tot_explained = np.cumsum(res_orig.pca_explained)
    ax_var.plot(res_orig.pca_explained, "-o", ms=3, label="Individual")
    ax_var.plot(tot_explained, "-o", ms=3, label="Accumulated")
    ax_var.set_title("Variance explained")
    ax_var.set_xlabel("# of dimension")
    ax_var.set_ylabel("% variance explained")
    ax_var.legend()
    fig.suptitle("Population responses, norm. by zscore (analyze_state_space_orig)")
    savefig(fig, "01_orig_population_responses")

    ax = plot3_tcn(res_orig.ps_score_3d[:, :, :3], grp_label=grp_label, view_info=2, traj_cmap=plt.get_cmap("cool")(np.linspace(0, 1, n_grp)))
    savefig(ax.figure, "02_orig_trajectory")

    # combine phase0 + phase180. Real MATLAB's `TCN_MP = [TCN_MP0 TCN_MP180]`
    # is a square-bracket horzcat on a 3D array -- concatenates along
    # dimension 2 (Cond, in MATLAB's own [Time,Cond,Neuron] layout) no
    # matter how many dims the array has, giving 10+10=20 conditions for
    # the same 115 neurons -- NOT a neuron-axis concatenation (an earlier
    # draft of this port got this backwards, concatenating neurons
    # instead and ending up with a phantom 230-"neuron" PCA that didn't
    # match `tnc_mp0`'s real 115 neurons in main_dim_reduction_trajectory
    # below). `cMP = [cMP0(:); cMP180(:)]` (230 entries) passed as
    # `neuron_label` in the real script is itself a real mismatch against
    # `TCN_MP`'s 115 actual neurons -- `neuron_label` isn't a real
    # parameter of the ported `analyze_state_space` (display-label only,
    # unused downstream), so this harmless inconsistency in the original
    # MATLAB demo doesn't carry over here.
    ss_mp = np.vstack([ss_mp0, ss_mp180])
    tcn_mp = np.concatenate([tcn_mp0, tcn_mp180], axis=1)
    cond_label = grp_label + grp_label
    print(f"combined ss_MP shape: {ss_mp.shape}, TCN_MP shape: {tcn_mp.shape}")

    traj_cmap = np.vstack([plt.get_cmap("cool")(np.linspace(0, 1, n_grp))[:, :3], plt.get_cmap("copper")(np.linspace(0, 1, n_grp))[:, :3]])
    res_combined = analyze_state_space(tcn_mp, grp_label=cond_label)
    print(f"combined analyze_state_space: pca_explained[:5] = {np.round(res_combined.pca_explained[:5], 2)}")

    ax = plot3_tcn(res_combined.ps_score_3d[:, :, :3], grp_label=cond_label, view_info=2, traj_cmap=traj_cmap)
    savefig(ax.figure, "03_combined_trajectory")

    tnc_mp = tcn_mp.transpose(0, 2, 1)
    res_tnc = analyze_state_space_tnc(tnc_mp)
    print(f"analyze_state_space_tnc: pca_explained[:5] = {np.round(res_tnc.pca_explained[:5], 2)}, rdm shape {res_tnc.rdm.shape}")

    fig, axes = plt.subplots(2, 3, figsize=(12, 7))
    axes[0, 0].imshow(res_tnc.ss_rsp, aspect="auto", cmap=get_parula_cmap())
    axes[0, 0].set_title(f"{res_tnc.ss_rsp.shape[0]} timepoints * {res_tnc.ss_rsp.shape[1]} neurons")
    axes[0, 0].set_xlabel("Neuron")
    axes[0, 0].set_ylabel("Time (tick)")

    axes[0, 1].plot(res_tnc.pairwise_dist)
    axes[0, 1].set_title(f"Pairwise distance ({res_tnc.pairwise_dist.shape[1]} pairs)")
    axes[0, 1].set_xlabel("Time (a.u.)")
    axes[0, 1].set_ylabel("Distance")

    im = axes[0, 2].imshow(res_tnc.rdm, cmap=get_parula_cmap())
    axes[0, 2].set_title("RDM (1-rho)")
    axes[0, 2].set_xlabel("gid")
    axes[0, 2].set_ylabel("gid")
    fig.colorbar(im, ax=axes[0, 2])

    tot_explained_tnc = np.cumsum(res_tnc.pca_explained)
    axes[1, 0].plot(res_tnc.pca_explained, "-o", ms=3, label="Individual")
    axes[1, 0].plot(tot_explained_tnc, "-o", ms=3, label="Accumulated")
    axes[1, 0].set_title("PCA, variance explained")
    axes[1, 0].legend()

    im2 = axes[1, 1].imshow(np.abs(res_tnc.pca_coef[:, :5]), aspect="auto", cmap=get_parula_cmap())
    axes[1, 1].set_title("PCA, |coef|")
    axes[1, 1].set_xlabel("PC")
    axes[1, 1].set_ylabel("Original dimension")
    fig.colorbar(im2, ax=axes[1, 1])
    axes[1, 2].axis("off")

    fig.suptitle("Population responses, norm. by zscore (analyze_state_space_tnc)")
    savefig(fig, "04_tnc_population_responses")

    return res_combined


def main_dim_reduction_trajectory(res_combined, cpsth):
    """Mirrors the real script's "apply dim red." cell: project each of
    TCN_MP0's 10 conditions through the combined analysis's own PCA
    coefficients (`res.pca.coef`), then plot the first 3 resulting PCs as
    a static 3D->2D trajectory via `plot3_tcn`."""
    if res_combined is None or not cpsth:
        return

    _ss_mp0, tcn_mp0, _c_mp0 = psth2ss(cpsth[(0, 0)])
    tnc_mp0 = tcn_mp0.transpose(0, 2, 1)  # [Time, Neuron, Cond]
    n_time, n_neuron, n_cond = tnc_mp0.shape

    pc_scores = np.empty((n_time, res_combined.pca_coef.shape[1], n_cond))
    for i_c in range(n_cond):
        pc_scores[:, :, i_c] = tnc_mp0[:, :, i_c] @ res_combined.pca_coef
    pc_scores = pc_scores.transpose(0, 2, 1)  # [Time, Cond, nPC]

    ax = plot3_tcn(pc_scores[:, :, :3], view_info=2)
    savefig(ax.figure, "05_dimred_trajectory")
    print(f"dim-red trajectory: pc_scores shape {pc_scores.shape}")


def main_synthetic_sine_wave():
    """Mirrors the real script's standalone sine/cosine cell (real lines
    ~70-89) -- unrelated to Motion Parallax data, exercises
    `plot_timecourse_md` on a synthetic `[Time, Neuron]` "stream" array
    instead. `randn`-injected noise means this never matches a MATLAB
    reference bit-for-bit (neither does the real script's own re-runs of
    itself) -- illustrative only, same as real MATLAB's own intent here.

    Real MATLAB wraps its own `imagesc(ss_rsp)` call in
    `setfig(2,1); gna; ...; gna; ...` (a 2-panel layout, evidently meant
    to place the heatmap and the `plot_timecourseMD` trajectory into one
    shared figure) -- confirmed via the MATLAB MCP tool that this doesn't
    actually work: `plot_timecourseMD`'s own trajectory plotting creates
    its own new figures internally regardless of the caller's current
    panel context, leaving the `setfig(2,1)` layout's second panel empty/
    orphaned. The underlying `ss_rsp`/`trig` computation is unchanged
    (re-confirmed identical formula and matching trajectory shape) --
    this port's existing two-separate-figures structure already matches
    what real MATLAB actually produces, no code change needed. Real
    MATLAB also produces a third figure here ("Population responses,
    norm. by zscore", `plot_timecourseMD`'s internal `analyze_state_space`
    plotting) this port doesn't replicate -- same established
    GUI-bits-stripped scope as `analyze_state_space`'s own Python port
    elsewhere (see CLAUDE.md).
    """
    rng = np.random.default_rng(0)
    sampling_rate = 100.0
    n_neuron = 200

    i_neuron = np.arange(1, n_neuron + 1)
    tick_time = np.arange(0, 1000 + 1e-9, 1 / sampling_rate)
    off_neuron = np.linspace(0, 5, n_neuron)

    ss_rsp = 2 * np.sin(np.pi * tick_time[:, None] + off_neuron[None, :])
    ss_rsp[:, i_neuron > 100] = np.cos(2 * np.pi * tick_time[:, None] + off_neuron[None, :])[:, i_neuron > 100]
    ss_rsp = ss_rsp + rng.standard_normal(ss_rsp.shape) * 0.01

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.imshow(ss_rsp.T, aspect="auto", cmap=get_parula_cmap())
    ax.set_xlabel("Time (tick)")
    ax.set_ylabel("Neuron")
    savefig(fig, "06_synthetic_heatmap")

    # real MATLAB's `trig = find(mod(tick_Time, 2)' == 0) * 10` -- indices
    # (1-based) where tick_time hits an exact multiple of 2, scaled by 10;
    # replicated index-for-index (0-based here) rather than reasoning
    # about it as a time value, to match real MATLAB's own literal
    # index-times-10 computation exactly.
    is_mult_of_2 = np.isclose(np.mod(tick_time, 2), 0, atol=1e-9)
    trig = (np.flatnonzero(is_mult_of_2) + 1) * 10
    trig = trig[:100]

    result = plot_timecourse_md("stream", ss_rsp, trig, -200, 1500, None, sampling_rate=sampling_rate)
    # n_neuron=200 here takes plot_timecourse_md's nNeuron>2 branch
    # (plot3_tcn, PCA trajectory) -- a single Axes3D, not a raster+psth pair.
    savefig(result.axes.figure, "07_synthetic_timecourse_md")
    print(f"synthetic sine-wave: ss_rsp shape {ss_rsp.shape}, {trig.size} triggers")


def main_probe_recording():
    """Mirrors the real script's final cell: real single-session,
    multi-unit spike data (`probe_recording_sample.mat`, 10 units, 207
    trials) through `plot_neuron_psths` -> `cluster_psths` -> `psth2ss`.

    Real MATLAB's own `plot_neuron_psths` call for this exact data used
    to crash before ever reaching `cluster_psths`/`psth2ss` (a real,
    pre-existing `nanstd`/`compute_avggrp.m` size-mismatch bug, confirmed
    via the MATLAB MCP tool, unrelated to this port) -- the user fixed it
    directly in the real MATLAB source, and a re-run afterward validated
    `plot_neuron_psths`/`cluster_psths` exactly (shapes, corner values,
    sums, and `cluster_psths`'s k-means *grouping* all matching -- see
    `tests/libss/test_statespace_libss.py`).

    Real MATLAB's own final line, `[ss_rsp rspTCN cF] = psth2ss(avg_psths)`,
    still passes `avg_psths` -- a single combined-population `Psth` struct
    (`plot_mpsths`'s own return value, `fieldnames` = struct field names
    like `x`/`mean`/`rate_rsp`, NOT per-neuron names) -- to `psth2ss`,
    which expects a cPSTH dict keyed by neuron name and iterates
    `fieldnames(psths)` expecting each to itself be a `Psth` struct; this
    specific line was untouched by the bug fix above and remains
    unconfirmed against a real MATLAB run (calling it as literally
    written would still error). Given `pop_psths` (the per-neuron dict
    `plot_neuron_psths` also returns) is exactly the `cPSTH`-shaped input
    `psth2ss` documents itself as expecting, and is already sitting right
    there as the 3rd return value, this uses `psth2ss(pop_psths)` instead
    -- the evidently-intended call, per this project's standing
    "implement the intended behavior" practice for real MATLAB bugs.
    Its shapes were confirmed to match real MATLAB's own
    `psth2ss(pop_psths)` (run directly, not via the script's literal
    `psth2ss(avg_psths)` line) exactly: `[1201, 10]`/`[1201, 1, 10]`.
    """
    if not PROBE_RECORDING_FPATH.exists():
        print(f"{PROBE_RECORDING_FPATH} not found -- skipping.")
        return

    from scipy.io import loadmat

    d = loadmat(str(PROBE_RECORDING_FPATH), squeeze_me=True)
    c_spikes = [np.atleast_1d(np.asarray(u, dtype=float)).ravel() for u in d["cSpikes"]]
    trial_start = np.asarray(d["trial_start"], dtype=float).ravel()
    rew_on = np.asarray(d["rew_on"], dtype=float).ravel()
    print(f"probe_recording_sample.mat: {len(c_spikes)} units, {trial_start.size} trials")

    axes, avg_psths, pop_psths = plot_neuron_psths(
        "timestamp", c_spikes, trial_start, -2000, 10000, None,
        n_row=2, n_col=3, event=rew_on, event_header=["RewOn"],
    )
    savefig(axes[0, 0].figure, "08_probe_neuron_psths")
    print(f"plot_neuron_psths: {len(pop_psths)} unit psths, avg_psths.rate_rsp shape {avg_psths.rate_rsp.shape}")

    cluster_result = cluster_psths(avg_psths.rate_rsp, test_diff=0)
    savefig(cluster_result.fig_dimred, "09a_probe_cluster_dimred")
    savefig(cluster_result.fig_kmeans, "09b_probe_cluster_kmeans")
    print(f"cluster_psths: cid_kmeans = {cluster_result.cid_kmeans}")

    ss_rsp, rsp_tcn, c_f = psth2ss(pop_psths)
    print(f"psth2ss(pop_psths): ss_rsp shape {ss_rsp.shape}, rspTCN shape {rsp_tcn.shape}, {len(c_f)} units")


if __name__ == "__main__":
    print("Loading Motion Parallax psth data (4 mp_type x phase combinations)...")
    cpsth = main_load_data()
    print()
    res_combined = main_analyze(cpsth)
    print()
    main_dim_reduction_trajectory(res_combined, cpsth)
    print()
    main_synthetic_sine_wave()
    print()
    main_probe_recording()
