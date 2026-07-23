# Port of Z:\km_lab\km_internal\protocol_specific\DARamping\pop_DASensor_ramping.m,
# a specific subset agreed with the user (this script has no author-marked
# stopping point like the other two DARamping scripts -- it just runs on
# to a clearly unrelated demo snippet at the very end):
#   - Lines 1-414: data loading + the basic population-PSTH-grid figure.
#   - Lines 523-627: "1D maze behavior" and "DA ramping appears with
#     training" figures -- including the plotm_xsession section this
#     port's own debugging session found and fixed a real ANALYSIS_ROOT
#     data-root bug in (see this session's history / CLAUDE.md).
#   - Lines 628-682: "relationship of DA ramping with behavior"
#     (COMPARE_BEH_RAMP.m, called at both grp_zscore=0 and grp_zscore=1)
#     plus the regress()/glmfit()-based follow-up (see libpopulation/
#     stats.py's ols_regress, a closed-form stand-in for both -- neither
#     is a real libkm file, both resolve to the MATLAB Statistics
#     Toolbox install, confirmed via the MATLAB MCP tool).
#   - Lines 683-709: "lick, speed, and DA" population-PSTH battery
#     (BM_ONE_TP/BM_THREE_TP/BM_SPD tags).
#   - Lines 800-987: "Reward size in blocks with baseline subtraction"
#     (population-PSTH battery + per-iF/iA grp_xlim-split DA traces +
#     6 plot_barpair panels + 3 scatter panels).
#   - Lines 989-1057: "1st session vs. 2nd session" comparison (needs
#     libbigtable/pd2cols.py, a new small port).
#
# This second round (stage 1 of the "full coverage, two stages" plan the
# user chose after flagging the first round's scope as too narrow) covers
# every section of lines 628-1096 that reuses already-ported machinery.
# Deferred to stage 2 (needs genuinely new library functions, not just
# parameter plumbing):
#   - Lines 710-799, 1059-1080: "teleport and pause"/"three teleports"/
#     "speed protocol"/"bar moving, teleport to one destination" sections
#     -- all route through DARMP_TP_PLOT_SESSION.m/DARMP_SPD_PLOT_SESSION.m,
#     which need modify_psth ('nullify' op), realign_psth, refine_psth
#     ('refine_group' op), and psth2rate ('peaktime' mode) -- none ported
#     anywhere in this project yet, real per-trial signal-realignment
#     logic, not parameter plumbing.
#
# Out of scope (confirmed unreproducible, not just deferred):
#   - Lines 417-432: disabled `if 0` block -- never executes in real MATLAB.
#   - Lines 434-469: 3D fiber-position/histology plots -- same
#     anatomical-visualization subsystem already excluded elsewhere in
#     this port.
#   - Lines 471-521: entirely commented-out "Stats" block -- nothing to port.
#   - Lines 1081-1096: "combine trial responses" -- loads raw per-trial
#     `*_raw.mat` files via a literal `Z:\HyungGoo\Analysis\` path (not
#     ANALYSIS_ROOT -- a real, pre-existing discrepancy in the source, not
#     a typo to "fix"), a different data granularity than anything else
#     this script loads.
#   - Lines 1097-1116: `global gPV` GUI-session-state block -- no
#     portable equivalent, ambient MATLAB-desktop session state.
#   - Lines 1117-1159: standalone sinusoidal-speed simulation snippet,
#     unrelated to any loaded data.
#
# Mirrors the MATLAB script's variable names/section order where
# practical so it can be diffed against the .m source directly.
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy import stats as sp_stats
from scipy.io import loadmat

import re

sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).parent.parent.parent / "protocol_general"))
from libbigtable.pd2cols import pd2cols
from libbigtable.pd2sessiondata import pd2sessiondata
from libbigtable.population_data import PopulationData, ResultSpec, load_population_data, transfer_beh_to_neurons
from libbigtable.tabular_dataset import get_datanames, load_tabular_dataset_info
from libpopulation.grouping import cols2grp, grpstats, is_uk_member
from libpopulation.plotting import _atitle, plot_bargrp, plot_barpair, plot_histsig, plot_scatter, plotsqscatter
from libpopulation.stats import ols_regress
from libtimeseries.colors import get_cmap
from libtimeseries.plot_timecourse import draw_refs, shade_plot
from libtimeseries.population import filter_psth, plot_mpsths, plot_mpsths_table
from libtimeseries.psth_io import dict_to_psth, load_psth_fpaths
from libutil.fullfact_vararg import fullfact_vararg
from libutil.split_axes import split_axes
from plotm_xsession import plotm_xsession

# --- EXP_ROOT equivalents ---------------------------------------------------
# Real values confirmed via the MATLAB MCP tool. ANALYSIS_ROOT here matches
# the *fixed* value (the real script originally never set this explicitly
# before calling LoadPopulationData5Key, silently falling back to a legacy
# Y:\NeuRLab\Analysis\ root missing this cohort's result files -- diagnosed
# and fixed by the user in the real .m file; this port uses the same
# corrected root).
DATA_ROOT = "Z:\\UchidaLab_repos\\HyungGoo\\"
ANALYSIS_ROOT = DATA_ROOT + "Analysis\\"
HYUNGGOO2_ROOT = "Z:\\UchidaLab_repos\\HyungGoo2\\"

LIM_LICK = (0, 15)
LIM_SPD = (0, 30)
LIM_PM = (-1.5, 3.5)
REW_ON = 7.2965
VR_RAMP_WIN = (-3.5, -1)
IMP_ON = 0
IMP_REW_WIN = (np.nan, -2)
ANT_REW_WIN = (-1, 0)
POST_REW_WIN = (0, 2)
# Real MATLAB script-level constants (lines 385/387) that the newly-ported
# sections below reference; not needed by anything ported earlier.
IND_PSTH = False
USE_STAR = False


def _modify_legend(ax, grp_idx, labels):
    """Best-effort Python analogue of libutil/modify_legend.m: replace the
    leading numeric group-id token in each existing legend entry's text
    with a human-readable label, preserving the rest of the string (the
    auto-generated "(N=..., r=..., p=...)" suffix plot_scatter/
    plotsqscatter already draw). Real MATLAB does this via legend-object
    text-string introspection/rewriting; matplotlib legend text objects
    can be edited directly, which is simpler and doesn't need the
    'data'-prefix-stripping/color-preservation workarounds the real
    function needs for MATLAB's own legend implementation quirks."""
    leg = ax.get_legend()
    if leg is None:
        return
    id_to_label = dict(zip(grp_idx, labels))
    for t in leg.get_texts():
        m = re.match(r"\s*(-?\d+\.?\d*)", t.get_text())
        if not m:
            continue
        gid = float(m.group(1))
        if gid in id_to_label:
            t.set_text(id_to_label[gid] + t.get_text()[m.end() :])

# Real psth .mat files store `event` (per-group median event timing) as a
# MATLAB `table` -- an MCOS class no Python .mat reader can deserialize
# (see protocol_general/save_event_info.m). The population-grid figure
# below is the only call in this script's scope that requests
# event_header=['RewOn'] (the fig_beh/fig_ramp sections' plot_mpsths calls
# don't pass event_header at all, using a hardcoded REW_ON reference line
# via draw_refs instead) -- so only the 3 families it plots
# (loc/lick/neuron_ab_LocOnV.mat) have sidecars, exported via the MATLAB
# MCP tool (read-only against Z:\; save_event_info.m's own dst_fpath
# argument points here instead of alongside the source file, avoiding any
# Z:\ write at all -- same precedent as pop_DA_Uncertainty.py's
# EVENT_SIDECAR_ROOT). Regenerate under event_sidecars/HyungGoo/<mid>/ if
# this cohort's real files ever change.
EVENT_SIDECAR_ROOT = Path(__file__).parent / "event_sidecars" / "HyungGoo"


def _check_event_sidecars(fnames, mice) -> None:
    """Warn (not raise -- Psth.event just stays None for anything missing,
    same graceful-degradation as a foreign file's unparseable ginfo/event
    elsewhere in this port) about any <fname>_eventinfo.mat sidecar this
    script expects but doesn't find under EVENT_SIDECAR_ROOT. This project
    is pure Python (no MATLAB engine dependency -- see pyproject.toml), so
    it cannot regenerate these itself; print the exact MATLAB snippet to
    run instead. An agent with the MATLAB MCP tool available should run
    that snippet directly (read-only against Z:\\) rather than making the
    user do it by hand."""
    missing = [
        (fname, int(mid))
        for fname in fnames
        for mid in mice
        if not (EVENT_SIDECAR_ROOT / str(int(mid)) / f"{Path(fname).stem}_eventinfo.mat").exists()
    ]
    if not missing:
        return
    print(f"WARNING: {len(missing)} event sidecar(s) missing under {EVENT_SIDECAR_ROOT} -- event vertical lines will be absent for these. Regenerate via MATLAB (read-only against Z:\\, e.g. through the MATLAB MCP tool):")
    print("  addpath('D:\\gitroot\\pylibkm\\protocol_general');")
    for fname, mid in missing:
        base = Path(fname).stem
        print(
            f"  save_event_info('{ANALYSIS_ROOT}{mid}\\{fname}', "
            f"'{EVENT_SIDECAR_ROOT}\\{mid}\\{base}_eventinfo.mat');"
        )


def _load_event_sidecars(fname: str, mice) -> dict:
    """Load <fname>_eventinfo.mat sidecars (see EVENT_SIDECAR_ROOT above),
    one file per mouse under EVENT_SIDECAR_ROOT/<mid>/. Returns
    {dataname: {event_header_name: array[n_grp]}} -- same shape
    Psth.event already uses when computed natively by this port (see
    psth_io.py's _safe_event)."""
    base = Path(fname).stem
    out = {}
    for mid in mice:
        sidecar_path = EVENT_SIDECAR_ROOT / str(int(mid)) / f"{base}_eventinfo.mat"
        if not sidecar_path.exists():
            continue
        raw = loadmat(str(sidecar_path), struct_as_record=False)
        for name, val in raw.items():
            if name.startswith("__"):
                continue
            s = val[0, 0] if isinstance(val, np.ndarray) else val
            ev = np.atleast_2d(np.asarray(s.event, dtype=float))
            headers_raw = np.atleast_2d(s.event_header).ravel()
            if ev.size == 0 or headers_raw.size == 0:
                continue
            headers = [str(np.asarray(h).ravel()[0]) for h in headers_raw]
            out[name] = {h: ev[:, j] for j, h in enumerate(headers)}
    return out


def _show_roi_ab_rewon(ax):
    """Port of DARAMP_SHOW_ROI_ab_RewOn.m -- 3 shaded task-epoch regions
    relative to reward onset. shade_plot's own facecolor/alpha defaults
    don't match this script's custom per-region styling, so this calls
    axvspan directly instead of shade_plot+post-hoc restyling."""
    ax.axvspan(IMP_ON, IMP_REW_WIN[1] + REW_ON, color=(0.9, 0.9, 0.9), alpha=0.2)
    ax.axvspan(ANT_REW_WIN[0] + REW_ON, ANT_REW_WIN[1] + REW_ON, color=(1, 0.7, 0.7), alpha=0.2)
    ax.axvspan(POST_REW_WIN[0] + REW_ON, POST_REW_WIN[1] + REW_ON, color=(0.7, 0.7, 1), alpha=0.2)


def _daramping_task_behavior(fig, aPD, bV, bVRDL, bBeh, bTRAINED, col, tD, FIRST_DAY_TAG, SESSION_LIM):
    """Port of DARAMPING_TASK_BEHAVIOR.m -- 8 gna cells (cells 2-9 of the
    caller's real MATLAB `setfig(3,3,'pop_VR_beh')` grid; cell 1 is the
    licking/speed panel, placed by the caller). 3 of these cells are
    further split via `split_axes` into 2 stacked sub-panels each,
    exactly matching real MATLAB's structure -- an earlier draft used a
    flat 5x2 grid of separate full-size cells instead of real
    `split_axes`-subdivided cells, which is visually wrong (caught by
    direct user review against MATLAB's own panel layout)."""
    cell2 = fig.add_subplot(3, 3, 2)
    s2 = split_axes(cell2, h=1, v=2)
    plot_histsig(aPD[bVRDL & bBeh, col["behn_antLick"]] - aPD[bVRDL & bBeh, col["behn_impLick"]], None, None, 0, ax=s2[0, 0])
    plot_histsig(aPD[bVRDL & bBeh, col["behn_antSpd"]] - aPD[bVRDL & bBeh, col["behn_impSpd"]], None, None, 0, ax=s2[1, 0])

    cell3 = fig.add_subplot(3, 3, 3)
    s3 = split_axes(cell3, h=1, v=2)
    ax_xlick, ax_xspeed = s3[1, 0], s3[0, 0]  # ax(2)=top=lick, ax(1)=bottom=speed, per real MATLAB

    beh_ids = aPD[bV, 0:5]
    beh_array = aPD[bV][:, [col["behn_antLick"], col["behn_impLick"], col["behn_postLick"]]]
    sdata, _, _ = pd2sessiondata(get_datanames(tD, FIRST_DAY_TAG)[0], beh_ids, beh_array)
    sdata = sdata[:, SESSION_LIM[0] - 1 : SESSION_LIM[1], :]
    plotm_xsession(sdata, individual_style="-", ebtype="bar", varname=["antLick", "impLick", "postLick"], ax=ax_xlick)
    _atitle(ax_xlick, "Lick")
    ax_xlick.set_xlim(SESSION_LIM[0] - 0.5, SESSION_LIM[1] + 0.5)
    ax_xlick.set_ylabel("Lick (licks/s)")

    m_spd, std_spd, gn = grpstats(aPD[bV, col["behn_avgSpd_TI"]], aPD[bV, 0], ["mean", "std", "gname"])
    gn = np.array([float(g) for g in gn])
    mid_runner = gn[m_spd > 5]
    b_runner = np.isin(aPD[:, 0], mid_runner)
    beh_ids2 = aPD[bV & b_runner]
    beh_array2 = aPD[bV & b_runner][:, [col["behn_antSpd"], col["behn_impSpd"], col["behn_postSpd"]]]
    sdata2, _, _ = pd2sessiondata(get_datanames(tD, FIRST_DAY_TAG)[0], beh_ids2, beh_array2)
    hi = min(SESSION_LIM[1], sdata2.shape[1])
    sdata2 = sdata2[:, SESSION_LIM[0] - 1 : hi, :]
    plotm_xsession(sdata2, individual_style="-", ebtype="bar", varname=["Ant. Spd", "Imp. Spd", "Post-reward Spd"], ax=ax_xspeed)
    draw_refs(0, np.nan, 0, ax=ax_xspeed)
    ax_xspeed.set_xlim(SESSION_LIM[0] - 0.5, SESSION_LIM[1] + 0.5)
    ax_xspeed.set_ylim(0, 25)
    ax_xspeed.set_xlabel("Training days")
    ax_xspeed.set_ylabel("Speed (cm/s)")
    _atitle(ax_xspeed, "Speed over session, runners")

    # cell4: real MATLAB's plot_histgrp calls here are commented out in
    # the source -- both sub-panels stay blank there too, so this cell
    # is intentionally left empty (not created at all).

    cell5 = fig.add_subplot(3, 3, 5)
    plotsqscatter(aPD[bTRAINED, col["behn_antLick"]], aPD[bTRAINED, col["behn_postLick"]], aPD[bTRAINED, 0], xl=(0, 12), show_grpmean=True, ax=cell5)
    cell5.set_xlabel("Ant. lick")
    cell5.set_ylabel("Post lick")

    # cell6: real MATLAB's next panel (line 75) re-plots the same pair
    # with 'grp_zscore', 1 -- a real plotsqscatter.m param not yet ported
    # to this project's plotsqscatter (per-group z-scoring before
    # plotting); skipped this round rather than extending the shared
    # function for one niche call. Cell intentionally left blank.

    cell7 = fig.add_subplot(3, 3, 7)
    plot_scatter(aPD[bTRAINED, col["behn_antLick"]] - aPD[bTRAINED, col["behn_impLick"]], aPD[bTRAINED, col["behn_avgSpd_TI"]], aPD[bTRAINED, 0], show_grpmean=True, ax=cell7)
    cell7.set_xlabel("net ant. lick")
    cell7.set_ylabel("Speed @ TI")

    cell8 = fig.add_subplot(3, 3, 8)
    plot_scatter(aPD[bTRAINED, col["behn_antLick"]] - aPD[bTRAINED, col["behn_impLick"]], aPD[bTRAINED, col["behn_impSpd"]] - aPD[bTRAINED, col["behn_antSpd"]], aPD[bTRAINED, 0], show_grpmean=True, ax=cell8)
    cell8.set_xlabel("Net ant. lick")
    cell8.set_ylabel(r"$\Delta$ Speed")

    # cell9: zscore variant, not ported -- same reasoning as cell6. Blank.


def main():
    import matplotlib.pyplot as plt

    # --- load tabular dataset -------------------------------------------
    cD = load_tabular_dataset_info(
        HYUNGGOO2_ROOT + r"BatchFiles\StateValue_batch - DAsRamping0719_20200525.tsv"
    )
    tD = cD
    data_tags, _, _ = get_datanames(cD)
    all_dataname, _, _ = get_datanames(cD, "all")

    # --- neuronal filters ------------------------------------------------
    VS_FILT = fullfact_vararg([159, 209, 210, 211, 213, 214, 215, 217, 218, 219], [np.nan], [np.nan], [0], [1])
    nkey_filt = VS_FILT

    neuron_behavior_filt = nkey_filt.copy()
    neuron_behavior_filt[:, 3] = -1
    neuron_behavior_filt[:, 4] = -1
    neuron_behavior_filt = np.vstack([neuron_behavior_filt, nkey_filt])

    _, mon_of_interest, session_of_interest = get_datanames(cD, "all")
    session_of_interest = [
        (list(range(min(s), max(s) + 1)) if len(s) else s) for s in session_of_interest
    ]
    mon_of_interest = [int(m) for m in mon_of_interest]

    # --- LoadPopulationData5Key -------------------------------------------
    # fpinfo excluded, same reasoning as the DARamping round (directory-
    # of-per-unit-files branch load_population_data doesn't support;
    # nothing in this ported scope reads fpinfo_* columns).
    results = [
        ResultSpec(
            ext="ep2_",
            header=["CELL", "Date", "sTime", "Protocol", "ParamMethod", "VStimType", "nTrial", "nCorr", "mDuration", "mITI",
                    "nStimCond", "StimConds", "nRew", "nTarDist", "nVisGain", "mITIBreak", "nITIBreak", "FreeMoveDur"],
            summary="exp_params.dat",
        ),
        ResultSpec(ext="beh_", header="CELL durTILick durITILick impLick antLick postLick impUnLick antUnLick postUnLick elapsed_time "
                   "avgSpd_TI maxSpd_TI avgSpd_ITI maxSpd_ITI impSpd antSpd postSpd impUnSpd antUnSpd postUnSpd", summary="beh.dat"),
        ResultSpec(ext="behn_", header="CELL durTILick durITILick impLick antLick postLick impUnLick antUnLick postUnLick elapsed_time "
                   "avgSpd_TI maxSpd_TI avgSpd_ITI maxSpd_ITI impSpd antSpd postSpd impUnSpd antUnSpd postUnSpd", summary="beh_norm.dat"),
        ResultSpec(ext="lickn_", header="CELL sLickLat sLickLatUn", summary="beh_lick_norm.dat"),
        ResultSpec(ext="vr1_", header=["CELL", "rRamp", "pRamp", "mean_rRamp", "pct_sigRamp", "mNormBase", "mNormRamp", "pRampMag", "bMainNorm"], summary="ramping_fp_v2.dat"),
        ResultSpec(
            ext="tp_",
            header=["CELL", "mT1_MEAN_PEAK", "mT2_MEAN_PEAK", "mT3_MEAN_PEAK", "mT4_MEAN_PEAK", "mT1_NB_RAMP", "mT2_NB_RAMP", "mT3_NB_RAMP",
                    "semT1_NB_RAMP", "semT2_NB_RAMP", "semT3_NB_RAMP", "sPeak1", "sPeak2", "sPeak3", "vPeak1", "vPeak2", "vPeak3",
                    "rTELE_NB_RAMP", "pTELE_NB_RAMP", "MC12_NB_RAMP", "MC13_NB_RAMP", "MC23_NB_RAMP", "pT1_REF_NB_RAMP", "pT2_REF_NB_RAMP",
                    "pT3_REF_NB_RAMP", "mT1_NB_BASE", "mT2_NB_BASE", "mT3_NB_BASE", "semT1_NB_BASE", "semT2_NB_BASE", "semT3_NB_BASE",
                    "rTELE_NB_BASE", "pTELE_NB_BASE", "MC12_NB_BASE", "MC13_NB_BASE", "MC23_NB_BASE", "pT1_REF_NB_BASE", "pT2_REF_NB_BASE",
                    "pT3_REF_NB_BASE", "mT1_NB_PRETELE", "mT2_NB_PRETELE", "mT3_NB_PRETELE", "semT1_NB_PRETELE", "semT2_NB_PRETELE",
                    "semT3_NB_PRETELE", "rTELE_NB_PRETELE", "pTELE_NB_PRETELE", "MC12_NB_PRETELE", "MC13_NB_PRETELE", "MC23_NB_PRETELE"],
            summary="teleport_summary_v11.dat",
        ),
        ResultSpec(
            ext="tpp_",
            header=["CELL", "mT1_MEAN_PEAK", "mT2_MEAN_PEAK", "mT3_MEAN_PEAK", "mT4_MEAN_PEAK", "mT1_PEAK", "mT2_PEAK", "mT3_PEAK", "mT4_PEAK",
                    "semT1_PEAK", "semT2_PEAK", "semT3_PEAK", "semT4_PEAK", "pT1_REF_PEAK", "pT2_REF_PEAK", "pT3_REF_PEAK", "pT4_REF_PEAK",
                    "pDIFF_PEAK", "MC_PEAK1", "MC_PEAK2", "MC_PEAK3", "MC_PEAK4", "MC_PEAK5", "MC_PEAK6", "mT1_NB_RAMP", "mT2_NB_RAMP",
                    "mT3_NB_RAMP", "semT1_NB_RAMP", "semT2_NB_RAMP", "semT3_NB_RAMP", "pT1_REF_NB_RAMP", "pT2_REF_NB_RAMP", "pT3_REF_NB_RAMP",
                    "pDIFF_NB_RAMP", "rTELE_NB_RAMP", "pTELE_NB_RAMP", "MC12_NB_RAMP", "MC13_NB_RAMP", "MC23_NB_RAMP", "mT1_NB_BASE",
                    "mT2_NB_BASE", "mT3_NB_BASE", "mT4_NB_BASE", "semT1_NB_BASE", "semT2_NB_BASE", "semT3_NB_BASE", "semT4_NB_BASE",
                    "rTELE_NB_BASE", "pTELE_NB_BASE", "MC_NB_BASE1", "MC_NB_BASE2", "MC_NB_BASE3", "MC_NB_BASE4", "MC_NB_BASE5", "MC_NB_BASE6",
                    "pT1_REF_NB_BASE", "pT2_REF_NB_BASE", "pT3_REF_NB_BASE", "pT4_REF_NB_BASE", "mT1_NB_PRETELE", "mT2_NB_PRETELE",
                    "mT3_NB_PRETELE", "semT1_NB_PRETELE", "semT2_NB_PRETELE", "semT3_NB_PRETELE", "rTELE_NB_PRETELE", "pTELE_NB_PRETELE",
                    "MC12_NB_PRETELE", "MC13_NB_PRETELE", "MC23_NB_PRETELE"],
            summary="teleport_pause_summary_v12.dat",
        ),
        ResultSpec(
            ext="ss_",
            header=["CELL", "mT1", "mT2", "mT3", "semT1", "semT2", "semT3", "pDiff", "mSIT1", "mSIT2", "mSIT3", "semSIT1", "semSIT2",
                    "semSIT3", "pSIDiff", "rSpd_Rsp", "pSpd_Rsp", "MC12_SIG", "MC13_SIG", "MC23_SIG"],
            summary="spd_v3.dat",
        ),
        ResultSpec(ext="fr_", header="CELL VStim Cue500 CueOn_RewOn Rew500 ITI BefMoveOnTI AftMoveOnTI BefMoveOnITI AftMoveOnITI "
                   "Cue2000 Rew2000 UnexpRew2000 BaseLine", summary="fr_norm.dat"),
        ResultSpec(ext="tm_", header=["CELL", "TP1", "TP2", "TP3", "TP1_N", "TP2_N", "TP3_N", "dT"], summary="model_teleport_v2.dat"),
        ResultSpec(
            ext="rs_",
            header=["CELL", "mSPD1", "mSPD2", "mSPD_TOT", "pDIFF_SPD", "mANT_LICK1", "mANT_LICK2", "mANT_LICK_TOT", "pDIFF_ANT_LICK",
                    "mPOST_LICK1", "mPOST_LICK2", "mPOST_LICK_TOT", "pDIFF_POST_LICK"],
            summary="var_rew_beh.dat",
        ),
        ResultSpec(ext="rsn_", header="CELL mRamp1_MIN_BASE mRamp2_MIN_BASE mRamp1_BASE mRamp2_BASE mT1 mT2 mT1_MIN_BASE mT2_MIN_BASE "
                   "mT1_BASE mT2_BASE", summary="fr_rewsz.dat"),
        ResultSpec(ext="rsz_", header="CELL mRampS_minBase mRampB_minBase semRampS_minBase semRampB_minBase pRamp_minBase mTeleS_minBase "
                   "mTeleB_minBase semTeleS_minBase semTeleB_minBase pTele_minBase mSumS_minBase mSumB_minBase semSumS_minBase "
                   "semSumB_minBase pSum_minBase mRampS_nb_Base mRampB_nb_Base semRampS_nb_Base semRampB_nb_Base pRamp_nb_Base "
                   "mTeleS_nb_Base mTeleB_nb_Base semTeleS_nb_Base semTeleB_nb_Base pTele_nb_Base mSumS_nb_Base mSumB_nb_Base "
                   "semSumS_nb_Base semSumB_nb_Base pSum_nb_Base", summary="ramping_var_rew.dat"),
        ResultSpec(ext="ph_", header="CELL MU SIGMA SPEC1 SPEC2 SPEC3 SPEC4 SPEC5 SPEC6 SPEC7", summary="fp_info.dat"),
        ResultSpec(ext="h_", header="CELL TargArea AP ML Z", summary=DATA_ROOT + r"Analysis\fiber_position_summary.dat"),
        ResultSpec(
            ext="sreg_",
            header=["CELL", "B1", "B2", "B3", "B4", "B1L", "B2L", "B3L", "B4L", "B1U", "B2U", "B3U", "B4U", "STATS1", "STATS2", "STATS3", "STAT4"],
            summary="spd_regress.dat",
        ),
    ]
    pop = load_population_data(mon_of_interest, session_of_interest, results, analysis_root=ANALYSIS_ROOT)

    # --- pre-filter aPD data --------------------------------------------
    bV = is_uk_member(pop.apd[:, :5], neuron_behavior_filt)
    pop = PopulationData(apd=pop.apd[bV, :], colname=pop.colname, col=pop.col, col2res=pop.col2res)
    aPD = pop.apd
    col = pop.col

    # --- quick add of values from psths ----------------------------------
    bALL = np.ones(aPD.shape[0], dtype=bool)
    bBeh = (aPD[:, 3] == -1) & (aPD[:, 4] == -1)
    bNeuron = ~bBeh
    bVR = is_uk_member(aPD[:, :5], get_datanames(cD, "VR_")[0])
    ctrl_names, _, _ = get_datanames(cD, "CTRL")
    bCTRL = np.zeros_like(bVR) if not ctrl_names else is_uk_member(aPD[:, :5], ctrl_names)
    bVRTRAINING = is_uk_member(aPD[:, :5], sorted(set(get_datanames(cD, "VR_DAY")[0]) - set(get_datanames(cD, "VR_LASTDAY")[0])))

    bVRD1 = is_uk_member(aPD[:, :5], get_datanames(cD, ["VR_DAY1"])[0])
    bVRD2 = is_uk_member(aPD[:, :5], get_datanames(cD, ["VR_DAY2"])[0])
    bVRD3 = is_uk_member(aPD[:, :5], get_datanames(cD, ["VR_DAY3"])[0])
    bVRDL = is_uk_member(aPD[:, :5], get_datanames(cD, ["VR_LASTDAY"])[0])

    # --- load psths -------------------------------------------------------
    MICE = mon_of_interest

    def _load_and_filter(fname: str, uk_filt) -> dict:
        fpaths = [f"{ANALYSIS_ROOT}{mid}\\{fname}" for mid in MICE]
        raw = load_psth_fpaths(fpaths)
        combined = {name: dict_to_psth(d) for name, d in raw.items()}
        filt_in, _ = filter_psth(combined, list(all_dataname), uk_filt)
        return filt_in

    lick_RewOn_sb_exp = _load_and_filter("lick_ab_RewOn_sb_expect.mat", neuron_behavior_filt[:, :3])
    neuron_RewOn_sb_exp = _load_and_filter("neuron_ab_RewOn_sb_expect.mat", neuron_behavior_filt)

    lick_RewOn = _load_and_filter("lick_ab_RewOn.mat", neuron_behavior_filt[:, :3])
    loc_RewOn = _load_and_filter("loc_ab_RewOn.mat", neuron_behavior_filt[:, :3])
    neuron_RewOn = _load_and_filter("neuron_ab_RewOn.mat", neuron_behavior_filt)

    loc_LocOnV = _load_and_filter("loc_ab_LocOnV.mat", neuron_behavior_filt[:, :3])
    lick_LocOnV = _load_and_filter("lick_ab_LocOnV.mat", neuron_behavior_filt[:, :3])
    neuron_LocOnV = _load_and_filter("neuron_ab_LocOnV.mat", neuron_behavior_filt)

    # event_header=['RewOn'] below needs Psth.event, which scipy.io can't
    # populate directly from real files (see EVENT_SIDECAR_ROOT above) --
    # merge in the MATLAB-side sidecar export instead.
    _check_event_sidecars(["loc_ab_LocOnV.mat", "lick_ab_LocOnV.mat", "neuron_ab_LocOnV.mat"], MICE)
    for _fname, _psths in (
        ("loc_ab_LocOnV.mat", loc_LocOnV),
        ("lick_ab_LocOnV.mat", lick_LocOnV),
        ("neuron_ab_LocOnV.mat", neuron_LocOnV),
    ):
        for name, ev in _load_event_sidecars(_fname, MICE).items():
            if name in _psths and ev:
                _psths[name].event = ev

    loc_VStimOn = _load_and_filter("loc_VStimOn.mat", neuron_behavior_filt[:, :3])
    lick_VStimOn = _load_and_filter("lick_VStimOn.mat", neuron_behavior_filt[:, :3])
    neuron_VStimOn = _load_and_filter("neuron_ab_VStimOn.mat", neuron_behavior_filt)

    phmtry_sum = _load_and_filter("photometry_signal_summary.mat", neuron_behavior_filt)

    pop = transfer_beh_to_neurons(pop, bBeh)
    aPD = pop.apd

    # --- population PSTHs for each protocol -------------------------------
    data_tags_clean = [t for t in data_tags if t]

    figs1, axes1, _avg1, _p1 = plot_mpsths_table(
        cD, data_tags_clean, lick_LocOnV, loc_LocOnV, neuron_LocOnV,
        n_col=4, n_row=1, event_header=["RewOn"], individual_psths=True,
    )
    for lim, row_axes in zip([LIM_LICK, LIM_SPD, LIM_PM], axes1):
        for ax in row_axes:
            if ax is not None:
                ax.set_ylim(lim)

    # --- lines 417-469 (disabled if-0 block + histology) are out of scope
    # -- see module docstring.
    print("Skipping the disabled if-0 block (417-432) and fiber-position histology (434-469): out of scope.")

    # --- fig. behavior of basic 1D maze task -------------------------------
    FIRST_DAY_TAG = "VR_DAY1"
    LAST_DAY_TAG = "VR_LASTDAY"
    bV = bVR & bBeh & ~bCTRL
    bTRAINED = bVR & bBeh & ~bCTRL & ~bVRTRAINING
    SESSION_LIM = (1, 15)

    fig_beh = plt.figure(figsize=(11, 11))
    cell1 = fig_beh.add_subplot(3, 3, 1)
    s1 = split_axes(cell1, h=1, v=2)
    ax_speed, ax_lick = s1[0, 0], s1[1, 0]  # ax(1)=bottom=speed, ax(2)=top=lick, per real MATLAB

    dnames_last, _, _ = get_datanames(cD, LAST_DAY_TAG)
    ft_lick, _ = filter_psth(lick_LocOnV, dnames_last)
    plot_mpsths(ft_lick, ax=ax_lick, individual_psths=True, errbar_type="line", x=[-2, 11.2])
    ax_lick.set_yticks(np.arange(0, 13, 4))
    draw_refs(0, REW_ON, ax=ax_lick)
    ax_lick.set_xticks([-2, 0, 2, 4, 6, 8, 10, 12])
    _atitle(ax_lick, "Licking from trained animals")
    ax_lick.set_xlabel("Time from scene movement (s)")
    ax_lick.set_ylabel("Lick (licks/s)")
    _show_roi_ab_rewon(ax_lick)

    ft_loc, _ = filter_psth(loc_LocOnV, dnames_last)
    plot_mpsths(ft_loc, ax=ax_speed, individual_psths=True, errbar_type="patch", x=[-2, 10.5])
    ax_speed.set_ylim(LIM_SPD)
    draw_refs(0, REW_ON, ax=ax_speed)
    ax_speed.set_xticks([-2, 0, 2, 4, 6, 8, 10])
    _atitle(ax_speed, "Running speed")
    ax_speed.set_xlabel("Time from scene movement (s)")
    ax_speed.set_ylabel("Speed (cm/s)")
    _show_roi_ab_rewon(ax_speed)

    _daramping_task_behavior(fig_beh, aPD, bV, bVRDL, bBeh, bTRAINED, col, tD, FIRST_DAY_TAG, SESSION_LIM)
    # no tight_layout() here -- it would override split_axes' carefully
    # computed positions (matching real MATLAB's own explicit 'position'
    # sets, which likewise don't get auto-adjusted afterward).

    # --- Fig. DA ramping appears as animals learn the task -----------------
    LASTDAY_TAG = "VR_LASTDAY"
    RAMP_WIN = VR_RAMP_WIN

    fig_ramp, ax_ramp = plt.subplots(2, 2, figsize=(11, 9))
    ax_ramp = ax_ramp.ravel()

    dnames_lastday, _, _ = get_datanames(cD, LASTDAY_TAG)
    ft_neuron, _ = filter_psth(neuron_LocOnV, dnames_lastday, neuron_behavior_filt)
    avg_psth, _ = plot_mpsths(ft_neuron, ax=ax_ramp[0], individual_psths=True, errbar_type="patch", x=[-2, 10.7])
    ax_ramp[0].set_ylim(LIM_PM)
    draw_refs(0, REW_ON, ax=ax_ramp[0])
    ax_ramp[0].set_xticks([-2, 0, 2, 4, 6, 8, 10])
    _atitle(ax_ramp[0], "1D VR maze")
    ax_ramp[0].set_xlabel("Time from scene movement (s)")
    ax_ramp[0].set_ylabel("DA (zsore)")
    sW = (REW_ON + RAMP_WIN[0], REW_ON + RAMP_WIN[1])
    shade_plot(ax_ramp[0], sW)

    b_twin = (avg_psth.x >= sW[0]) & (avg_psth.x < sW[1])
    xx = np.tile(avg_psth.x[b_twin], avg_psth.rate_rsp.shape[0])
    yy = avg_psth.rate_rsp[:, b_twin].ravel()
    b_v = ~np.isnan(xx) & ~np.isnan(yy)
    r_avg_ramp, p_avg_ramp = sp_stats.pearsonr(xx[b_v], yy[b_v])
    print(f"rAvgRamp={r_avg_ramp:.4f}, pAvgRamp={p_avg_ramp:.4g}")
    m_ramp1, std_ramp1, sem_ramp1 = grpstats(aPD[bVRDL & bNeuron, col["vr1_rRamp"]], np.zeros(np.count_nonzero(bVRDL & bNeuron)), ["mean", "std", "sem"])
    print(f"mRamp1={m_ramp1}, stdRamp1={std_ramp1}, semRamp1={sem_ramp1}")
    ax_ramp[0].set_ylim(-1, 2)

    r_ramp, grp1 = cols2grp(aPD[bVRD1, col["vr1_rRamp"]], 1, aPD[bVRD2, col["vr1_rRamp"]], 2, aPD[bVRD3, col["vr1_rRamp"]], 3, aPD[bVRDL, col["vr1_rRamp"]], 4)
    p_ramp, _ = cols2grp(aPD[bVRD1, col["vr1_pRamp"]], 1, aPD[bVRD2, col["vr1_pRamp"]], 2, aPD[bVRD3, col["vr1_pRamp"]], 3, aPD[bVRDL, col["vr1_pRamp"]], 4)
    plot_bargrp(r_ramp, grp1, is_sig=p_ramp < 0.05, y_ref=0, yl=(-0.2, 0.7), ax=ax_ramp[1])
    ax_ramp[1].set_xlabel("Traning day")
    ax_ramp[1].set_ylabel("Ramping R")
    ax_ramp[1].set_xticks([1, 2, 3, 4])
    ax_ramp[1].set_xticklabels(["1", "2", "3", "LastDay"])

    bV2 = bNeuron & ~bCTRL
    # TODO remove this filter (removed, 7/23/2026 HRK) -- matches real
    # MATLAB's own removal; see this session's diagnosis of the
    # plotm_xsession crash for why this line doesn't actually change
    # anything (the excluded rows are NaN, not merely non-positive, so
    # the removed clause would have excluded them either way).
    rspER = aPD[bV2, col["fr_Rew2000"]] - aPD[bV2, col["fr_BaseLine"]]
    rspUR = aPD[bV2, col["fr_UnexpRew2000"]] - aPD[bV2, col["fr_BaseLine"]]
    rspCR = aPD[bV2, col["fr_Cue2000"]] - aPD[bV2, col["fr_BaseLine"]]
    rspRR = aPD[bV2, col["vr1_mNormRamp"]] - aPD[bV2, col["vr1_mNormBase"]]
    sdata, _, _mid_list = pd2sessiondata(
        get_datanames(cD, "VR_DAY1")[0], aPD[bV2, :], np.column_stack([rspER / rspUR, rspCR / rspUR, rspRR / rspUR])
    )
    _hpl, nVS, *_ = plotm_xsession(sdata, individual_style=".", ebtype="bar", varname=["Exp", "Cue", "Ramp"], ax=ax_ramp[2])
    ax_ramp[2].set_xlim(0, 15)
    ax_ramp[2].set_ylim(-0.2, 1.3)
    draw_refs(0, np.nan, 0, ax=ax_ramp[2])

    bV3 = bVR & ~bCTRL & ~bVRTRAINING
    RmpMag = aPD[:, col["vr1_mNormRamp"]] - aPD[:, col["vr1_mNormBase"]]
    plot_scatter(aPD[bV3, col["vr1_rRamp"]], RmpMag[bV3], aPD[bV3, 0], show_grpmean=True, ax=ax_ramp[3])
    ax_ramp[3].set_xlabel("Ramping R")
    ax_ramp[3].set_ylabel("Ramping mag.")

    fig_ramp.tight_layout()

    # --- relationship of DA ramping with behavior (628-682) -----------------
    bV4 = bVR & bNeuron & ~bCTRL & ~bVRTRAINING & (
        bVRDL
        | is_uk_member(aPD[:, :5], get_datanames(cD, "VR_SPD")[0])
        | is_uk_member(aPD[:, :5], get_datanames(cD, "VR_ONE_TP")[0])
        | is_uk_member(aPD[:, :5], get_datanames(cD, "VR_THREE_TP")[0])
    )

    def _compare_beh_ramp(ramp_val, grp_zscore, fig, show_ci=1):
        """Port of COMPARE_BEH_RAMP.m: 5 plot_scatter panels of behavior
        measures vs. ramping R, at a given grp_zscore setting."""
        axs = fig.subplots(2, 3).ravel()
        specs = [
            (aPD[bV4, col["behn_antLick"]], "Ant. lick"),
            (aPD[bV4, col["behn_antLick"]] - aPD[bV4, col["behn_impLick"]], "Net ant. lick (licks/s)"),
            (aPD[bV4, col["behn_avgSpd_TI"]], "Avg. speed (cm/s)"),
            (aPD[bV4, col["behn_impSpd"]] - aPD[bV4, col["behn_antSpd"]], "Ant. slowdown(cm/s)"),
            (aPD[bV4, col["behn_impSpd"]], "Imp. speed (cm/s)"),
        ]
        for ax, (xv, xlabel) in zip(axs, specs):
            plot_scatter(xv, ramp_val[bV4], aPD[bV4, 0], show_grpmean=True, grp_zscore=grp_zscore, show_ci=show_ci, ax=ax)
            ax.set_xlabel(xlabel)
            ax.set_ylabel("Ramping R")
        axs[-1].axis("off")
        fig.tight_layout()

    ramp_val = aPD[:, col["vr1_rRamp"]]
    fig_cmp_raw = plt.figure(figsize=(15, 8))
    _compare_beh_ramp(ramp_val, 0, fig_cmp_raw)
    fig_cmp_raw.suptitle("Ramping vs. behavior (raw)")

    fig_cmp_z = plt.figure(figsize=(15, 8))
    _compare_beh_ramp(ramp_val, 1, fig_cmp_z)
    fig_cmp_z.suptitle("Ramping vs. behavior (per-group z-scored)")

    def _grpstats_cols(x2d, grp, stat):
        x2d = np.atleast_2d(np.asarray(x2d, dtype=float))
        if x2d.shape[0] == 1 and x2d.shape[1] != 1:
            x2d = x2d.T
        return np.column_stack([grpstats(x2d[:, j], grp, stat) for j in range(x2d.shape[1])])

    Y_rb = ramp_val[bV4]
    X_rb = np.column_stack([
        aPD[bV4, col["behn_antLick"]] - aPD[bV4, col["behn_impLick"]],
        aPD[bV4, col["behn_avgSpd_TI"]],
    ])
    G_rb = aPD[bV4, 0]

    reg_all = ols_regress(X_rb, Y_rb)
    print(f"[ramp~beh, all sessions] B={reg_all.b}, glmfit-style coef_p={reg_all.coef_p}")

    mX_rb = _grpstats_cols(X_rb, G_rb, "mean")
    mY_rb = grpstats(Y_rb, G_rb, "mean")
    reg_avg = ols_regress(mX_rb, mY_rb)
    print(f"[ramp~beh, session avg] B={reg_avg.b}, glmfit-style coef_p={reg_avg.coef_p}")

    # per-animal z-score. MATLAB's zscore.m normalizes by N-1 (ddof=1 --
    # see CLAUDE.md's "Two precision gotchas" note) AND, unlike this
    # project's usual NaN-skipping convention, does NOT skip NaNs: a
    # plain (non-nan-aware) mean/std over a column containing any NaN
    # propagates NaN to the WHOLE column. Using nanmean/nanstd here
    # instead would silently keep more rows valid than real MATLAB does
    # for any per-animal group with a partial NaN -- a real mismatch
    # caught by comparing against a live MATLAB run (per-animal-z B
    # came back completely different, not just numerically close).
    # ols_regress's own NaN-row-dropping still applies consistently
    # after this, matching regress()'s documented NaN-row removal.
    zX_rb = np.full(X_rb.shape, np.nan)
    zY_rb = np.full(Y_rb.shape, np.nan)
    for mid in np.unique(G_rb):
        m = G_rb == mid
        zX_rb[m] = (X_rb[m] - np.mean(X_rb[m], axis=0)) / np.std(X_rb[m], axis=0, ddof=1)
        zY_rb[m] = (Y_rb[m] - np.mean(Y_rb[m])) / np.std(Y_rb[m], ddof=1)
    reg_z = ols_regress(zX_rb, zY_rb)
    print(f"[ramp~beh, per-animal z] B={reg_z.b}")

    # --- lick, speed, and DA (683-709) ---------------------------------------
    prots = ["BM_ONE_TP", "BM_THREE_TP", "BM_SPD"]
    figs_bb, axes_bb, _avg_bb, _p_bb = plot_mpsths_table(
        cD, prots, lick_LocOnV, loc_LocOnV, neuron_LocOnV,
        individual_psths=False, n_col=3, n_row=2,
        event_header=["RewOn", "LocTele_V", "SCENE_PAUSE_CD"], v_col=[1 / 4, 1 / 4, 1 / 3],
    )
    for row_axes, lim in zip(axes_bb, [(0, 15), (0, 20), (-1.5, 2.5)]):
        for ax in row_axes:
            if ax is not None:
                ax.set_ylim(lim)
    # real MATLAB's post-hoc findobj(...,'tag','m')-based legend relabeling
    # (e.g. 'Long Tele.'/'Short Tele.'/'Pause'/'Normal') is MATLAB-line-
    # handle introspection with no clean Python equivalent -- see
    # _modify_legend's own docstring above; skipped here since it only
    # touches legend text, not plotted data.

    # --- Reward size in blocks with baseline subtraction (800-987) ----------
    figs_rs1, axes_rs1, _avg_rs1, _p_rs1 = plot_mpsths_table(
        cD, ["VR_REW_SIZE2"], lick_LocOnV, loc_LocOnV, neuron_LocOnV,
        individual_psths=False, n_col=3, n_row=2,
        event_header=["RewOn", "LocTele_V"], v_col=[1 / 4, 1 / 4, 1 / 3],
        base_sub_win=[[np.nan, np.nan], [np.nan, np.nan], [-1, 0]],
    )
    for row_axes, lim in zip(axes_rs1, [(0, 15), (0, 20), (-0.5, 2.3)]):
        for ax in row_axes:
            if ax is not None:
                ax.set_ylim(lim)
                ax.set_xticks([0, 4, 8])
                ax.set_xlim(-1, 10)

    REW_OFF = 3.0
    bVRRSZ2 = is_uk_member(aPD[:, :5], get_datanames(cD, ["VR_REW_SIZE2"])[0])
    bV_rsz = bVRRSZ2
    cmap4 = get_cmap(4)

    # Real MATLAB: setfig(3,3,'pop_rew_size_traces'), 2 gna cells (one
    # per iF), each split_axes(gca,1,2) into 2 STACKED sub-panels
    # (iA=1=bottom, iA=2=top) -- not 4 separate full-size grid cells. An
    # earlier draft used a flat, uniform 2x2 grid instead, which is
    # visually wrong (caught by direct user review against MATLAB's own
    # panel layout, same issue as fig_beh's/rs_barpairs').
    fig_rs2 = plt.figure(figsize=(9, 8))
    dnames_rsz2 = get_datanames(cD, "VR_REW_SIZE2")[0]
    ft_neuron_rsz, _ = filter_psth(neuron_LocOnV, dnames_rsz2, neuron_behavior_filt)
    for i_f in range(2):
        cell = fig_rs2.add_subplot(3, 3, i_f + 1)
        s = split_axes(cell, h=1, v=2)
        for i_a in range(2):
            ax = s[i_a, 0]
            if i_a == 0:
                grp_xlim = np.array([[-2, 5.13], [-2, 5.13], [-2, np.nan], [-2, np.nan]])
            else:
                grp_xlim = np.array([[-2, np.nan], [-2, np.nan], [-2, 7.4], [-2, 7.4]])
            if i_f == 1:
                grp_xlim[:, 1] = grp_xlim[:, 1] + REW_OFF
            avg_psth_rsz, _ = plot_mpsths(
                ft_neuron_rsz, ax=ax, individual_psths=IND_PSTH, errbar_type="patch",
                x=[-2, 11.0], base_lim=[-2, -1], grp_xlim=grp_xlim, event_header="RewOn",
            )
            if avg_psth_rsz is None:
                continue
            ax.set_ylim(-0.5, 2.5)
            if i_a == 0:
                ax.axvline(3.65, color=cmap4[1])
                ax.axhline(0, color="k", linestyle=":", linewidth=0.5)
            else:
                shade_plot(ax, [3.65, 3.65 + 2.3125])
            ax.set_xticks([0, 4, 8, 12])
            _atitle(ax, "Reward size in blocks")
            ax.set_xlabel("Time from scene movement (s)")
            ax.set_ylabel("DA (zscore)")
    # no tight_layout() here -- see fig_beh's identical note above.

    # Real MATLAB: setfig(3,3,'pop_rew_size'), 4 gna cells (of 9; cells
    # 5-9 unused). Cells 1 and 4 are split_axes(gca,2,1) (side-by-side,
    # not stacked -- h=2 columns, v=1 row) with both halves used; cells 2
    # and 3 are also split the same way but only the left half (the
    # reused original axes, since no subsequent axes() call switches
    # away) is ever plotted on, leaving the right half blank. An earlier
    # draft used a flat, uniform 3x2 grid of 6 full-size panels instead,
    # which is visually wrong (caught by direct user review against
    # MATLAB's own panel layout, same issue as fig_beh's).
    fig_rs3 = plt.figure(figsize=(11, 11))
    bV_beh_rsz = bV_rsz & bBeh

    cell1 = fig_rs3.add_subplot(3, 3, 1)
    c1 = split_axes(cell1, h=2, v=1)
    ax_postlick, ax_antlick = c1[0, 0], c1[0, 1]
    plot_barpair(
        aPD[bV_beh_rsz][:, [col["rs_mPOST_LICK1"], col["rs_mPOST_LICK2"]]],
        aPD[bV_beh_rsz][:, [col["rs_pDIFF_POST_LICK"], col["rs_pDIFF_POST_LICK"]]] < 0.05,
        ax=ax_postlick,
    )
    ax_postlick.set_ylabel("Post-reward lick (licks/s)")
    ax_postlick.set_xticks([1, 2]); ax_postlick.set_xticklabels(["Small", "Large"])
    ax_postlick.set_xlim(0.5, 2.5)
    _atitle(ax_postlick, "PostLick")

    plot_barpair(
        aPD[bV_beh_rsz][:, [col["rs_mANT_LICK1"], col["rs_mANT_LICK2"]]],
        aPD[bV_beh_rsz][:, [col["rs_pDIFF_ANT_LICK"], col["rs_pDIFF_ANT_LICK"]]] < 0.05,
        ax=ax_antlick,
    )
    ax_antlick.set_ylabel("Ant. lick (licks/s)")
    ax_antlick.set_xticks([1, 2]); ax_antlick.set_xticklabels(["Small", "Large"])
    ax_antlick.set_xlim(0.5, 2.5)
    _atitle(ax_antlick, "AntLick")

    cell2 = fig_rs3.add_subplot(3, 3, 2)
    c2 = split_axes(cell2, h=2, v=1)
    ax_speed = c2[0, 0]  # right half (c2[0, 1]) unused, matches real MATLAB
    plot_barpair(
        aPD[bV_beh_rsz][:, [col["rs_mSPD1"], col["rs_mSPD2"]]],
        aPD[bV_beh_rsz][:, [col["rs_pDIFF_SPD"], col["rs_pDIFF_SPD"]]] < 0.05,
        ax=ax_speed,
    )
    ax_speed.set_ylabel("Speed (cm/s)")
    ax_speed.set_xticks([1, 2]); ax_speed.set_xticklabels(["Small", "Large"])
    _atitle(ax_speed, "Speed")

    cell3 = fig_rs3.add_subplot(3, 3, 3)
    c3 = split_axes(cell3, h=2, v=1)
    ax_ramp = c3[0, 0]  # right half (c3[0, 1]) unused, matches real MATLAB
    plot_barpair(
        aPD[bV_rsz][:, [col["rsz_mRampS_nb_Base"], col["rsz_mRampB_nb_Base"]]],
        aPD[bV_rsz][:, [col["rsz_pRamp_nb_Base"], col["rsz_pRamp_nb_Base"]]] < 0.05,
        yl=(-0.25, 1.5), ax=ax_ramp,
    )
    ax_ramp.set_xticks([1, 2]); ax_ramp.set_xticklabels(["Small", "Large"])
    ax_ramp.set_ylabel("DA (zscore)")
    _atitle(ax_ramp, "mean Ramp")

    cell4 = fig_rs3.add_subplot(3, 3, 4)
    c4 = split_axes(cell4, h=2, v=1)
    ax_sumbase, ax_telebase = c4[0, 0], c4[0, 1]
    plot_barpair(
        aPD[bV_rsz][:, [col["rsz_mSumS_nb_Base"], col["rsz_mSumB_nb_Base"]]],
        aPD[bV_rsz][:, [col["rsz_pSum_nb_Base"], col["rsz_pSum_nb_Base"]]] < 0.05,
        yl=(-0.25, 1.5), ax=ax_sumbase,
    )
    ax_sumbase.set_xticks([1, 2]); ax_sumbase.set_xticklabels(["Small", "Large"])
    ax_sumbase.set_ylabel("DA (zscore)")

    plot_barpair(
        aPD[bV_rsz][:, [col["rsz_mTeleS_nb_Base"], col["rsz_mTeleB_nb_Base"]]],
        aPD[bV_rsz][:, [col["rsz_pTele_nb_Base"], col["rsz_pTele_nb_Base"]]] < 0.05,
        yl=(-0.5, 3.0), ax=ax_telebase,
    )
    ax_telebase.set_xticks([1, 2]); ax_telebase.set_xticklabels(["Small", "Large"])
    ax_telebase.set_ylabel("DA (zscore)")
    _atitle(ax_telebase, "Tele. Rsp")

    vEmp, g_rsz = cols2grp(aPD[bV_rsz][:, [col["rsz_mTeleS_nb_Base"], col["rsz_mTeleB_nb_Base"]]], [1, 2])
    vBase, _ = cols2grp(aPD[bV_rsz][:, [col["rsz_mSumS_nb_Base"], col["rsz_mSumB_nb_Base"]]], [1, 2])
    vMinBase, _ = cols2grp(aPD[bV_rsz][:, [col["rsz_mSumS_minBase"], col["rsz_mSumB_minBase"]]], [1, 2])

    fig_rs4, ax_rs4 = plt.subplots(1, 3, figsize=(15, 4.5))
    # g_rsz groups by reward size (Small=1/Large=2, from the Tele cols2grp
    # call above) -- real MATLAB reuses this same variable for the scatter
    # below despite the call's own legend text ('Avg ramp'/'Tele. rsp')
    # implying a data-SOURCE grouping (Sum vs Tele) instead. Replicated
    # literally (not "fixed") -- looks like a real, pre-existing
    # inconsistency in the lab's own analysis script, not something to
    # silently correct; the custom legend relabel itself isn't reproduced
    # (see _modify_legend's docstring), so this only shows the default
    # per-group r/p legend, not the possibly-mismatched text.
    xx_rs4 = np.concatenate([aPD[bV_rsz, col["rsz_mSumS_nb_Base"]], aPD[bV_rsz, col["rsz_mTeleS_nb_Base"]]])
    yy_rs4 = np.concatenate([aPD[bV_rsz, col["rsz_mSumB_nb_Base"]], aPD[bV_rsz, col["rsz_mTeleB_nb_Base"]]])
    plotsqscatter(xx_rs4, yy_rs4, g_rsz, ax=ax_rs4[0])
    ax_rs4[0].set_xlabel("Resp, small Rew.")
    ax_rs4[0].set_ylabel("Resp, big Rew.")

    plot_scatter(vEmp, vBase, g_rsz, show_grpmean=True, ax=ax_rs4[1])
    ax_rs4[1].set_xlabel("Data")
    ax_rs4[1].set_ylabel("Model, base")
    draw_refs(0, 0, 0, ax=ax_rs4[1])

    plot_scatter(vEmp, vMinBase, g_rsz, show_grpmean=True, ax=ax_rs4[2])
    ax_rs4[2].set_xlabel("Data")
    ax_rs4[2].set_ylabel("Model, min base")
    draw_refs(0, 0, 0, ax=ax_rs4[2])
    fig_rs4.tight_layout()

    # --- 1st session vs. 2nd session (989-1057) ------------------------------
    TASK_TAG = "VR"
    bVRONETP1 = is_uk_member(aPD[:, :5], get_datanames(cD, [f"{TASK_TAG}_ONE_TP1"])[0])
    bVRONETP2 = is_uk_member(aPD[:, :5], get_datanames(cD, [f"{TASK_TAG}_ONE_TP2"])[0])
    bVRTHREETP1 = is_uk_member(aPD[:, :5], get_datanames(cD, [f"{TASK_TAG}_THREE_TP1"])[0])
    bVRTHREETP2 = is_uk_member(aPD[:, :5], get_datanames(cD, [f"{TASK_TAG}_THREE_TP2"])[0])
    bVRSPD1 = is_uk_member(aPD[:, :5], get_datanames(cD, [f"{TASK_TAG}_SPD1"])[0])
    bVRSPD2 = is_uk_member(aPD[:, :5], get_datanames(cD, [f"{TASK_TAG}_SPD2"])[0])

    mids_dbg, rVROneTP = pd2cols(aPD[:, 0], aPD[:, col["tpp_rTELE_NB_RAMP"]], bVRONETP1 & bNeuron, bVRONETP2 & bNeuron)
    _, rVRThreeTP = pd2cols(aPD[:, 0], aPD[:, col["tp_rTELE_NB_RAMP"]], bVRTHREETP1 & bNeuron, bVRTHREETP2 & bNeuron)
    _, rVRSpd = pd2cols(aPD[:, 0], aPD[:, col["ss_rSpd_Rsp"]], bVRSPD1 & bNeuron, bVRSPD2 & bNeuron)
    print(f"[pd2cols check] mids={mids_dbg}")
    print(f"[pd2cols check] rVROneTP={rVROneTP}")
    print(f"[pd2cols check] rVRThreeTP={rVRThreeTP}")
    print(f"[pd2cols check] rVRSpd={rVRSpd}")
    _, rVRRamp1 = pd2cols(aPD[:, 0], aPD[:, col["vr1_rRamp"]], bVRONETP1 & bNeuron, bVRONETP2 & bNeuron)
    _, rVRRamp2 = pd2cols(aPD[:, 0], aPD[:, col["vr1_rRamp"]], bVRTHREETP1 & bNeuron, bVRTHREETP2 & bNeuron)
    _, rVRRamp3 = pd2cols(aPD[:, 0], aPD[:, col["vr1_rRamp"]], bVRSPD1 & bNeuron, bVRSPD2 & bNeuron)
    _, pVRRamp1 = pd2cols(aPD[:, 0], aPD[:, col["vr1_pRamp"]], bVRONETP1 & bNeuron, bVRONETP2 & bNeuron)
    _, pVRRamp2 = pd2cols(aPD[:, 0], aPD[:, col["vr1_pRamp"]], bVRTHREETP1 & bNeuron, bVRTHREETP2 & bNeuron)
    _, pVRRamp3 = pd2cols(aPD[:, 0], aPD[:, col["vr1_pRamp"]], bVRSPD1 & bNeuron, bVRSPD2 & bNeuron)
    rVRDL_ = aPD[bVRDL & bNeuron, col["vr1_rRamp"]]
    pVRDL_ = aPD[bVRDL & bNeuron, col["vr1_pRamp"]]
    print(f"[pd2cols check] rVRRamp1={rVRRamp1}")
    print(f"[pd2cols check] rVRDL n={rVRDL_.size} sum={np.nansum(rVRDL_):.6g}")

    rVRAll = np.vstack([rVROneTP, rVRThreeTP, rVRSpd])
    gVRAll = np.concatenate([
        np.ones(rVROneTP.shape[0]), np.full(rVRThreeTP.shape[0], 2.0), np.full(rVRSpd.shape[0], 3.0),
    ])

    rVRRampAll = np.vstack([rVRRamp1, rVRRamp2, rVRRamp3])
    pVRRampAll = np.vstack([pVRRamp1, pVRRamp2, pVRRamp3])
    gVRRampAll = np.concatenate([
        np.ones(rVRRamp1.shape[0]), np.full(rVRRamp2.shape[0], 2.0), np.full(rVRRamp3.shape[0], 3.0),
    ])

    fig_learn, ax_learn = plt.subplots(1, 3, figsize=(15, 4.5))
    plotsqscatter(rVRAll[:, 0], rVRAll[:, 1], gVRAll, xl=(-1, 1), ax=ax_learn[0])
    ax_learn[0].set_xlabel("Regrss R, 1st session")
    ax_learn[0].set_ylabel("Regrss R, 2st session")
    _modify_legend(ax_learn[0], [1, 2, 3], ["TP to Same", "Three TPs", "Speed"])

    plotsqscatter(rVRRampAll[:, 0], rVRRampAll[:, 1], gVRRampAll, xl=(-0.2, 0.5), ax=ax_learn[1])
    ax_learn[1].set_xlabel("Ramping R, 1st session")
    ax_learn[1].set_ylabel("Ramping R, 2st session")
    _modify_legend(ax_learn[1], [1, 2, 3], ["TP to Same", "Three TPs", "Speed"])

    y_bar_learn = np.concatenate([rVRDL_, rVRRampAll[:, 0], rVRRampAll[:, 1]])
    grp_bar_learn = np.concatenate([np.zeros(rVRDL_.shape[0]), gVRRampAll, 0.1 + gVRRampAll])
    is_sig_bar_learn = np.concatenate([pVRDL_, pVRRampAll[:, 0], pVRRampAll[:, 1]]) < 0.05
    plot_bargrp(y_bar_learn, grp_bar_learn, is_sig=is_sig_bar_learn, y_ref=0, use_star=USE_STAR, ax=ax_learn[2])
    fig_learn.tight_layout()

    print("Stopping here: this round's (stage 1) scope ends at line 1057. "
          "Teleport/pause/three-teleport/speed sections (628-799, 1059-1096) "
          "deferred to a follow-up round -- they need new modify_psth/"
          "realign_psth/refine_psth/psth2rate primitives. Lines 1097-1159 "
          "(global gPV GUI state, standalone speed-profile simulation) are "
          "confirmed unreproducible.")

    return {
        "cD": cD, "tD": tD, "aPD": aPD, "col": col,
        "bVR": bVR, "bCTRL": bCTRL, "bNeuron": bNeuron, "bBeh": bBeh,
        "bVRD1": bVRD1, "bVRD2": bVRD2, "bVRD3": bVRD3, "bVRDL": bVRDL,
        "figs": [figs1, fig_beh, fig_ramp],
        "named_figs": {
            "cmp_raw": fig_cmp_raw,
            "cmp_z": fig_cmp_z,
            "beh_battery": figs_bb,
            "rew_size_pop": figs_rs1,
            "rew_size_traces": fig_rs2,
            "rew_size_barpairs": fig_rs3,
            "rew_size_scatter": fig_rs4,
            "learning": fig_learn,
        },
        "r_avg_ramp": r_avg_ramp, "p_avg_ramp": p_avg_ramp,
        "nVS": nVS,
        "reg_all": reg_all, "reg_avg": reg_avg, "reg_z": reg_z,
    }


if __name__ == "__main__":
    main()
