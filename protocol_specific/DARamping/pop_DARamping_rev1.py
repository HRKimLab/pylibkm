# Port of Z:\km_lab\km_internal\protocol_specific\DARamping\pop_DARamping_rev1.m,
# lines 1-604 as agreed with the user, following the exact same
# exclusion precedent already established across the three other
# DARamping-family ports in this project:
#   - Lines 421-519: 3D fiber-position/histology plots
#     (plot_histology_3D/plot_histology_coronal_projection) -- same
#     anatomical-visualization subsystem excluded in every other round.
#   - Lines 561-604: "opponent traces protocol, plot speed profile" -- a
#     standalone sinusoidal-speed simulation unrelated to any loaded
#     data, the same category as pop_DASensor_ramping.py's excluded
#     tail simulation (just appearing earlier in this script instead).
#
# Unlike pop_DA_GCaMP_ramping.py, this script's own LoadTuningCurvesKey/
# DistributeNeuronMap/MatchNeuronKey call (lines 281-326) and its
# GET_TRAINING_DAYS/add_pcd_col call (lines 355-357) are BOTH commented
# out in the real source -- not deferred-but-relevant, genuinely inert
# in this script -- so this port has no tuning-curve loading and no
# VRTrStart/VRTrEnd/BMTrStart/BMTrEnd columns. Its boolean-flag block is
# also much smaller: only bALL/bBeh/bNeuron/bVR are actually assigned
# (bBM/bVRTRAINING/bGFP/bVRD1..DL/bBMD1..DL are all commented out too).
#
# Mirrors the MATLAB script's variable names/section order where
# practical so it can be diffed against the .m source directly.
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).parent))
from libbigtable.population_data import PopulationData, ResultSpec, load_population_data, transfer_beh_to_neurons
from libbigtable.tabular_dataset import get_datanames, load_tabular_dataset_info
from libpopulation.grouping import is_uk_member
from libtimeseries.population import filter_psth, plot_mpsths_table
from libtimeseries.psth_io import dict_to_psth, load_psth_fpaths
from libutil.fullfact_vararg import fullfact_vararg

# --- VirMEn_Def / EXP_ROOT equivalents --------------------------------------
# No portable equivalent -- lab-network path-resolution infrastructure,
# same category as pop_DA_GCaMP_ramping.py's DATA_ROOT (see CLAUDE.md).
# Real value confirmed via the MATLAB MCP tool (EXP_ROOT('HyungGoo2')) --
# note this is the "HyungGoo2" data root, distinct from
# pop_DA_GCaMP_ramping.py's "HyungGoo" root.
DATA_ROOT = "Z:\\UchidaLab_repos\\HyungGoo2\\"
ANALYSIS_ROOT = DATA_ROOT + "Analysis\\"
# KEY_COLS/LIM_LICK/LIM_SPD/LIM_PM are never assigned in this real
# script at all -- they're inherited from the caller's ambient MATLAB
# workspace (this whole DARamping script family is normally run in
# sequence within one MATLAB session). Confirmed via the MATLAB MCP tool
# to carry the same values as every other DARamping-family port in this
# project: KEY_COLS=[1 2 3 4 5], LIM_LICK=[0 15], LIM_SPD=[0 30],
# LIM_PM=[-1.5 3.5].
LIM_LICK = (0, 15)
LIM_SPD = (0, 30)
LIM_PM = (-1.5, 3.5)

# Real MATLAB sets `gP.cmap = gP.cs.autumn;` (line 524, persists as a
# script-global through every plot_mpsths_table call in this round's
# scope -- lines 528-530, 534-536, 546-548, 553-555, 557-559) right
# before the population-PSTH-grid section. `get_cmap.m` (libutil) reads
# that global directly: `gP.cs.autumn` is itself a cell array indexed by
# n_color (1..5), confirmed via the MATLAB MCP tool by inspecting the
# live workspace's `gP.cs.autumn` value (0-255 RGB scale, normalized to
# 0-1 by `resolve_cmap` below). Without this, plot_mpsths/plot_mpsths_table
# fall back to the plain default palette (colors.get_cmap), which is
# real MATLAB's behavior only when gP.cmap is unset -- not the case here.
AUTUMN_CMAP = {
    1: [[30, 30, 30]],
    2: [[255, 0, 0], [255, 100, 0]],
    3: [[255, 0, 0], [255, 100, 0], [255, 180, 0]],
    4: [[255, 0, 0], [255, 100, 0], [255, 180, 0], [30, 30, 30]],
    5: [[255, 0, 0], [255, 85, 0], [255, 170, 0], [255, 255, 0], [40, 40, 40]],
}

# Real psth .mat files store `event` as a MATLAB `table` (an MCOS class)
# scipy.io can't deserialize -- see pop_DA_GCaMP_ramping.py's identical
# note. Population-grid calls in this script's scope request
# event_header columns 'RewOn'/'TELEPORT_CD'/'VSTIM_ON_CD' across 9 psth
# families (lick/loc/neuron x LocOnV/RewOn/VStimOn) -- broader than
# pop_DASensor_ramping.py's 3-family scope, since this script's two main
# plot_mpsths_table calls (open-loop ab LocOnV, closed-loop ab RewOn)
# both request events, plus a third "temp" exploratory call ab VStimOn.
EVENT_SIDECAR_FAMILIES = [
    "lick_ab_LocOnV.mat", "loc_ab_LocOnV.mat", "neuron_ab_LocOnV.mat",
    "lick_ab_RewOn.mat", "loc_ab_RewOn.mat", "neuron_ab_RewOn.mat",
    "lick_VStimOn.mat", "loc_VStimOn.mat", "neuron_ab_VStimOn.mat",
]


def _check_event_sidecars(fnames, mice) -> None:
    """Same pattern as pop_DASensor_ramping.py's _check_event_sidecars --
    warn (not raise) about missing sidecars and print the exact MATLAB
    snippet to regenerate them, since this project has no MATLAB engine
    dependency and can't regenerate them itself."""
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


EVENT_SIDECAR_ROOT = Path(__file__).parent / "event_sidecars" / "HyungGoo2_rev1"


def _load_event_sidecars(fname: str, mice) -> dict:
    """Load <fname>_eventinfo.mat sidecars (see EVENT_SIDECAR_ROOT
    above), one file per mouse under EVENT_SIDECAR_ROOT/<mid>/. Returns
    {dataname: {event_header_name: array[n_grp]}}."""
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


def main():
    # --- neuronal filters for each brain area of interest -------------------
    # Real MATLAB reassigns VS_FILT four times (lines 32-35); only the
    # last (line 35) survives to first use -- the earlier three are dead
    # code, not alternate configs to union.
    VS_FILT = fullfact_vararg(
        [241, 243, 244, 245, 249, 253, 269, 272, 273, 276, 277, 265, 271, 278, 280, 282, 283, 285, 288],
        [np.nan], [np.nan], [0], [1],
    )
    nkey_filt = VS_FILT

    # add filter for behavior (-1, -1)
    neuron_behavior_filt = nkey_filt.copy()
    neuron_behavior_filt[:, 3] = -1
    neuron_behavior_filt[:, 4] = -1
    neuron_behavior_filt = np.vstack([neuron_behavior_filt, nkey_filt])

    # --- load tabular dataset ------------------------------------------------
    cD = load_tabular_dataset_info(
        DATA_ROOT + r"BatchFiles\StateValue_batch - DARampingRev1_20200429.tsv"
    )
    tD = cD
    data_tags, _, _ = get_datanames(cD)
    all_dataname, _, _ = get_datanames(cD, "all")

    # Real MATLAB (line 28): [~, MonkOfInterest, SessionOfInterest] =
    # get_datanames(tD, 'all') -- the UN-expanded per-tag session list,
    # which is what LoadPopulationData5Key.m actually requires (it
    # explicitly errors if only the OTHER, range-expanded variable this
    # script also computes -- CellOfInterest, line 47-57 -- exists
    # instead, calling that one "deprecated"). CellOfInterest itself is
    # real but never read anywhere after being computed in this script
    # (dead code, same category as other unused-variable computations
    # already documented elsewhere in this project) -- do not use its
    # min:max range-expansion logic for session_of_interest here.
    _, mon_of_interest, session_of_interest = get_datanames(tD, "all")
    mon_of_interest = [int(m) for m in mon_of_interest]

    # --- LoadPopulationData5Key -----------------------------------------------
    # `fpinfo` (ResultsExt='fpinfo', ResultsSummary='\fpinfo\') is a
    # directory-of-per-unit-files spec -- load_population_data doesn't
    # support that branch (see CLAUDE.md), excluded here, same as the
    # GCaMP round. Nothing in this round's scope reads any fpinfo_* column.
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
        ResultSpec(
            ext="vr1_",
            header=["CELL", "rRamp", "pRamp", "mean_rRamp", "pct_sigRamp", "mNormBase", "mNormRamp", "pRampMag",
                    "bMainNorm", "b0", "b1", "b0L", "b0H", "b1L", "b1H"],
            summary="ramping_fp_v3.dat",
        ),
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
            ext="ss3_",
            header=["CELL", "mT1", "mT2", "mT3", "semT1", "semT2", "semT3", "pDiff", "mSIT1", "mSIT2", "mSIT3", "semSIT1", "semSIT2",
                    "semSIT3", "pSIDiff", "rSpd_Rsp", "pSpd_Rsp", "MC12_SIG", "MC13_SIG", "MC23_SIG"],
            summary="spd_v3.dat",
        ),
        ResultSpec(
            ext="ss_",
            header=["CELL", "mT1", "mT2", "mT3", "semT1", "semT2", "semT3", "pDiff",
                    "mSIT1", "mSIT2", "mSIT3", "semSIT1", "semSIT2", "semSIT3", "pSIDiff", "rTest_SI_nbBase", "pTest_SI_nbBase",
                    "MC12_SIG", "MC13_SIG", "MC23_SIG",
                    "mT1_FR", "mT2_FR", "mT3_FR", "semT1_FR", "semT2_FR", "semT3_FR", "pDiff_FR",
                    "mSIT1_FR", "mSIT2_FR", "mSIT3_FR", "semSIT1_FR", "semSIT2_FR", "semSIT3_FR", "pSIDiff_FR",
                    "rTest_BefRew", "pTest_BefRew", "rTest_BefRew_nbBase", "pTest_BefRew_nbBase", "rTest_SI_FR", "pTest_SI_FR"],
            summary="spd_v4.dat",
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
        ResultSpec(
            ext="teltrs_",
            header=["CELL", "mPostLickS", "mPostLickL", "semPostLickS", "semPostLickL", "pPostLickDiff",
                    "mAntLickS", "mAntLickL", "semAntLickS", "semAntLickL", "pAntLickDiff",
                    "mRampS", "mRampL", "semRampS", "semRampL", "pRampDiff",
                    "mTeleStndS", "mTeleStndL", "mTeleEnvS", "mTeleEnvL", "semTeleStndS", "semTeleStndL", "semTeleEnvS", "semTeleEnvL",
                    "mBaseStndS", "mBaseStndL", "mBaseEnvS", "mBaseEnvL", "semBaseStndS", "semBaseStndL", "semBaseEnvS", "semBaseEnvL",
                    "mBefTrialStart", "semBefTrialStart"],
            summary="tele_bet_tracks_w_diff_rew_v4.dat",
        ),
        ResultSpec(
            ext="rpcp_",
            header=["CELL", "rRamp_Norm", "pRamp_Norm", "mean_rRamp_Norm", "pct_sigRamp_Norm",
                    "rRamp_Comp", "pRamp_Comp", "mean_rRamp_Comp", "pct_sigRamp_Comp"],
            summary="rampR_comparison_v2.dat",
        ),
        ResultSpec(
            ext="rpcp2_",
            header=["CELL", "mITILick", "mNormLick", "mInactLick", "semITILick", "semNormLick", "semInactLick",
                    "pITILickRef", "pNormLickRef", "pInactLickRef", "pAntLickDiff",
                    "mRampMag", "mInactRampMag", "semRampMag", "semInactRampMag", "pRampMagRef", "pInactRampMagRef", "pRampMagDiff",
                    "mRewRsp", "mInactRewRsp", "semRewRsp", "semInactRewRsp", "pRewRspkRef", "pInactRewRspkRef", "pRewRspDiff",
                    "mRewRsp_nb_PRew", "mInactRewRsp_nb_PRew", "semRewRsp_nb_PRew", "semInactRewRsp_nb_PRew",
                    "pRewRspkRef_nb_PRew", "pInactRewRspkRef_nb_PRew", "pRewRspDiff_nb_PRew",
                    "mNormAvgSpd", "mInactAvgSpd", "semNormAvgSpd", "semInactAvgSpd", "pNormAvgSpd", "pInactAvgSpd", "pAvgSpd_BefRewDiff"],
            summary="1Dtrack_comparison_v1.dat",
        ),
    ]
    pop = load_population_data(mon_of_interest, session_of_interest, results, analysis_root=ANALYSIS_ROOT)

    # --- pre-filter aPD data --------------------------------------------------
    bV = is_uk_member(pop.apd[:, :5], neuron_behavior_filt)
    pop = PopulationData(apd=pop.apd[bV, :], colname=pop.colname, col=pop.col, col2res=pop.col2res)
    aPD = pop.apd
    col = pop.col

    # --- quick add of values from psths ---------------------------------------
    # Only bALL/bBeh/bNeuron/bVR are actually assigned in real MATLAB --
    # bBM/bVRTRAINING/bGFP/bVRD1..DL/bBMD1..DL are all commented out in
    # this script (unlike pop_DA_GCaMP_ramping.m, where the equivalent
    # lines are live).
    bALL = np.ones(aPD.shape[0], dtype=bool)
    bBeh = (aPD[:, 3] == -1) & (aPD[:, 4] == -1)
    bNeuron = ~bBeh
    bVR = is_uk_member(aPD[:, :5], get_datanames(cD, "VR_")[0])

    # --- load psths -------------------------------------------------------
    MICE = mon_of_interest

    def _load_and_filter(fname: str, uk_filt) -> dict:
        fpaths = [f"{ANALYSIS_ROOT}{mid}\\{fname}" for mid in MICE]
        raw = load_psth_fpaths(fpaths)
        combined = {name: dict_to_psth(d) for name, d in raw.items()}
        for name, ev in _load_event_sidecars(fname, MICE).items():
            if name in combined and ev:
                combined[name].event = ev
        filt_in, _ = filter_psth(combined, list(all_dataname), uk_filt)
        return filt_in

    _check_event_sidecars(EVENT_SIDECAR_FAMILIES, MICE)

    lick_RewOn_sb_exp = _load_and_filter("lick_ab_RewOn_sb_expect.mat", neuron_behavior_filt[:, :3])
    neuron_RewOn_sb_exp = _load_and_filter("neuron_ab_RewOn_sb_expect.mat", neuron_behavior_filt)

    lick_RewOn = _load_and_filter("lick_ab_RewOn.mat", neuron_behavior_filt[:, :3])
    loc_RewOn = _load_and_filter("loc_ab_RewOn.mat", neuron_behavior_filt[:, :3])
    neuron_RewOn = _load_and_filter("neuron_ab_RewOn.mat", neuron_behavior_filt)

    loc_LocOnV = _load_and_filter("loc_ab_LocOnV.mat", neuron_behavior_filt[:, :3])
    lick_LocOnV = _load_and_filter("lick_ab_LocOnV.mat", neuron_behavior_filt[:, :3])
    neuron_LocOnV = _load_and_filter("neuron_ab_LocOnV.mat", neuron_behavior_filt)

    loc_VStimOn = _load_and_filter("loc_VStimOn.mat", neuron_behavior_filt[:, :3])
    lick_VStimOn = _load_and_filter("lick_VStimOn.mat", neuron_behavior_filt[:, :3])
    neuron_VStimOn = _load_and_filter("neuron_ab_VStimOn.mat", neuron_behavior_filt)

    neuron_TelePause = _load_and_filter("neuron_ab_TelePause.mat", neuron_behavior_filt)

    # transfer behavior results to neurons
    pop = transfer_beh_to_neurons(pop, bBeh)
    aPD = pop.apd

    # --- population PSTHs for each protocol, averaged across animals --------
    # open loop protocols, ab LocOnV
    figs1, axes1, _avg1, _p1 = plot_mpsths_table(
        cD, list(data_tags[0:10]), lick_LocOnV, loc_LocOnV, neuron_LocOnV,
        n_col=4, n_row=1, event_header=["RewOn", "TELEPORT_CD"], individual_psths=False,
        cmap=AUTUMN_CMAP,
    )
    for lim, row_axes in zip([LIM_LICK, LIM_SPD, LIM_PM], axes1):
        for ax in row_axes:
            if ax is not None:
                ax.set_ylim(lim)

    # test: real MATLAB's data_tags([end-2 end]) -- the tag 3rd-from-last
    # and the last tag, individual psths + individual events
    tags_end2_end = [data_tags[-3], data_tags[-1]]
    figs_test, axes_test, _avg_test, _p_test = plot_mpsths_table(
        cD, tags_end2_end, lick_LocOnV, loc_LocOnV, neuron_LocOnV,
        n_col=4, n_row=1, event_header=["RewOn", "TELEPORT_CD"], individual_psths=True,
        cmap=AUTUMN_CMAP,
    )

    # closed loop protocols, ab RewOn
    figs2, axes2, _avg2, _p2 = plot_mpsths_table(
        cD, list(data_tags[10:]), lick_RewOn, loc_RewOn, neuron_RewOn,
        n_col=4, n_row=1, event_header=["VSTIM_ON_CD", "TELEPORT_CD"], individual_psths=False, check_ginfo=False,
        cmap=AUTUMN_CMAP,
    )
    for lim, row_axes in zip([LIM_LICK, LIM_SPD, LIM_PM], axes2):
        for ax in row_axes:
            if ax is not None:
                ax.set_ylim(lim)

    # temp: same data_tags([end-2 end]) pair, ab VStimOn and ab RewOn
    figs_temp1, axes_temp1, _avg_t1, _p_t1 = plot_mpsths_table(
        cD, tags_end2_end, lick_VStimOn, loc_VStimOn, neuron_VStimOn,
        n_col=4, n_row=1, event_header=["VSTIM_ON_CD", "TELEPORT_CD", "RewOn"], individual_psths=False, check_ginfo=False,
        cmap=AUTUMN_CMAP,
    )
    figs_temp2, axes_temp2, _avg_t2, _p_t2 = plot_mpsths_table(
        cD, tags_end2_end, lick_RewOn, loc_RewOn, neuron_RewOn,
        n_col=4, n_row=1, event_header=["VSTIM_ON_CD", "TELEPORT_CD"], individual_psths=False, check_ginfo=False,
        cmap=AUTUMN_CMAP,
    )

    # --- lines 421-519 (3D fiber-position histology) and 561-604
    # (opponent-traces simulation) are out of scope -- see module docstring.
    print("Skipping 3D fiber-position histology (421-519) and the opponent-traces simulation (561-604): out of scope.")
    print("Stopping here: this round's agreed scope ends at line 604.")

    return {
        "cD": cD, "tD": tD, "aPD": aPD, "col": col,
        "bALL": bALL, "bBeh": bBeh, "bNeuron": bNeuron, "bVR": bVR,
        "figs": {
            "open_loop": figs1, "open_loop_test": figs_test,
            "closed_loop": figs2, "temp_vstim": figs_temp1, "temp_rewon": figs_temp2,
        },
    }


if __name__ == "__main__":
    main()
