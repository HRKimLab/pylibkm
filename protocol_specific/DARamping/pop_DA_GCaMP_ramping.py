# Port of Z:\km_lab\km_internal\protocol_specific\DARamping\pop_DA_GCaMP_ramping.m,
# lines 1-433 (data loading, filtering, and the plot_mpsths_table calls).
# Lines 434-509 of the real script (3D fiber-position/histology plots --
# plot_histology_3D/plot_histology_coronal_projection/mBRAIN_AREA) are
# explicitly OUT OF SCOPE -- a separate anatomical-visualization subsystem
# with no PSTH/population data involved, no overlap with anything pylibkm
# has built, and user-confirmed excluded. Lines 418-432 (an `if 0` block)
# are not ported either -- they never execute in real MATLAB.
#
# Mirrors the MATLAB script's variable names/section order where
# practical so it can be diffed against the .m source directly.
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).parent))
from get_training_days import get_training_days
from libbigtable.population_data import PopulationData, ResultSpec, load_population_data, transfer_beh_to_neurons
from libbigtable.tabular_dataset import get_datanames, load_tabular_dataset_info
from libbigtable.tuning_curves import TuningCurveSpec, load_tuning_curves_5key, match_neuron_5key
from libpopulation.grouping import is_uk_member
from libtimeseries.population import filter_psth, plot_mpsths_table
from libtimeseries.psth_io import dict_to_psth, load_psth_fpaths
from libutil.fullfact_vararg import fullfact_vararg

# --- VirMEn_Def / EXP_ROOT equivalents --------------------------------------
# No portable equivalent -- lab-network path-resolution infrastructure,
# same category as load_psth_files.m's EXP_ROOT dependency (see
# CLAUDE.md). Real value confirmed via the MATLAB MCP tool
# (EXP_ROOT('HyungGoo')).
DATA_ROOT = "Z:\\UchidaLab_repos\\HyungGoo\\"
ANALYSIS_ROOT = DATA_ROOT + "Analysis\\"
# KEY_COLS is hardcoded to the first 5 columns throughout this port
# (confirmed via the MATLAB MCP tool: KEY_COLS = [1 2 3 4 5] in real
# usage), matching this project's established "first 5 columns are
# always the unitkey5" convention -- no separate constant needed.
LIM_LICK = (0, 15)
LIM_SPD = (0, 30)
LIM_PM = (-1.5, 3.5)

# Real psth .mat files store `event` as a MATLAB `table` (an MCOS class) --
# confirmed empirically (via the MATLAB MCP tool and independently via
# pymatreader) that no Python .mat reader can deserialize it; only MATLAB
# itself can. `protocol_general/save_event_info.m` (no 1:1 correspondence
# to a real .m file, hence protocol_general/ per this project's file-
# organization rule -- see CLAUDE.md) is a one-time export run via the
# MATLAB MCP tool that converts each real file's per-dataname `event`
# table into a plain `event` (numeric array) + `event_header` (cell array
# of column names) sidecar file, saved in the SAME folder as its source
# .mat file under Z:\ -- user-directed placement (explicitly confirmed
# before writing, since this task otherwise avoids touching Z:\); the
# export only ever creates the new *_eventinfo.mat file, never
# overwrites/edits an existing one. Only the 3 real files this script
# actually plots with event_header=['RewOn'] (lick/loc/neuron_ab_LocOnV.mat)
# have sidecars -- regenerate via save_event_info.m if that set changes.


def _load_event_sidecars(fname: str, mice) -> dict:
    """Load <fname>_eventinfo.mat sidecars (see save_event_info.m),
    co-located with each mouse's source .mat file under ANALYSIS_ROOT,
    across `mice`. Returns {dataname: {event_header_name: array[n_grp]}}
    -- same shape Psth.event already uses when computed natively by this
    port (see psth_io.py's _safe_event)."""
    base = Path(fname).stem
    out = {}
    for mid in mice:
        sidecar_path = Path(f"{ANALYSIS_ROOT}{int(mid)}\\{base}_eventinfo.mat")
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
    VS_FILT = np.vstack(
        [
            fullfact_vararg([81, 110, 123, 124, 127, 128, 132, 133, 134, 137, 139, 140, 143, 146], [np.nan], [np.nan], [0], [1]),
            fullfact_vararg([108], list(range(1, 14)), [np.nan], [0], [1]),
            fullfact_vararg([112], list(range(1, 11)), [np.nan], [0], [1]),
        ]
    )
    nkey_filt = VS_FILT

    # add filter for behavior (-1, -1)
    neuron_behavior_filt = nkey_filt.copy()
    neuron_behavior_filt[:, 3] = -1
    neuron_behavior_filt[:, 4] = -1
    neuron_behavior_filt = np.vstack([neuron_behavior_filt, nkey_filt])

    GFP_FILT = np.array(
        [
            [179, np.nan, np.nan, 0, 1],
            [182, np.nan, np.nan, 0, 1],
            [183, np.nan, np.nan, 0, 1],
            [185, np.nan, np.nan, 0, 1],
            [186, np.nan, np.nan, 0, 1],
            [187, np.nan, np.nan, 0, 1],
        ]
    )

    # --- load tabular dataset ------------------------------------------------
    tD = load_tabular_dataset_info(
        DATA_ROOT + r"BatchFiles\training_record_batch - DARamping_20200429.tsv"
    )
    data_tags, _, _ = get_datanames(tD)
    all_dataname, _, _ = get_datanames(tD, "all")

    _, mon_of_interest, session_of_interest = get_datanames(tD, "all")
    mon_of_interest = np.asarray(mon_of_interest)
    mon_of_interest_filt = np.intersect1d(np.unique(neuron_behavior_filt[:, 0]), mon_of_interest)
    b_monk = np.isin(mon_of_interest, mon_of_interest_filt)
    mon_of_interest = mon_of_interest[b_monk]
    session_of_interest = [s for s, keep in zip(session_of_interest, b_monk) if keep]

    # include cells not in the table but within the range (test conditions
    # etc.) -- necessary to plot photometry info.
    session_of_interest = [
        (list(range(min(s), max(s) + 1)) if len(s) else s) for s in session_of_interest
    ]
    mon_of_interest = [int(m) for m in mon_of_interest]

    # --- LoadPopulationData5Key ----------------------------------------------
    # `fpinfo` (ResultsExt='fpinfo', ResultsSummary='\fpinfo\') is a
    # directory-of-per-unit-files spec -- load_population_data doesn't
    # support that branch (see CLAUDE.md), so it's excluded here. Nothing
    # up to line 433 of the real script reads any fpinfo_* column.
    results = [
        ResultSpec(
            ext="ep_",
            header=[
                "CELL", "Date", "sTime", "Protocol", "ParamMethod", "VStimType", "nTrial", "nCorr", "mDuration", "mITI",
                "nStimCond", "StimConds", "nRew", "nTarDist", "nVisGain", "mITIBreak", "nITIBreak", "FreeMoveDur",
            ],
            summary=DATA_ROOT + r"Analysis\experiment_parameters.dat",
        ),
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
            header="CELL durTILick durITILick impLick antLick postLick impUnLick antUnLick postUnLick elapsed_time "
            "avgSpd_TI maxSpd_TI avgSpd_ITI maxSpd_ITI impSpd antSpd postSpd impUnSpd antUnSpd postUnSpd",
            summary="beh.dat",
        ),
        ResultSpec(
            ext="behn_",
            header="CELL durTILick durITILick impLick antLick postLick impUnLick antUnLick postUnLick elapsed_time "
            "avgSpd_TI maxSpd_TI avgSpd_ITI maxSpd_ITI impSpd antSpd postSpd impUnSpd antUnSpd postUnSpd",
            summary="beh_norm.dat",
        ),
        ResultSpec(ext="lickn_", header="CELL sLickLat sLickLatUn", summary="beh_lick_norm.dat"),
        ResultSpec(
            ext="vr1_",
            header=["CELL", "rRamp", "pRamp", "mean_rRamp", "pct_sigRamp", "mNormBase", "mNormRamp", "pRampMag"],
            summary="ramping_fp_v2.dat",
        ),
        ResultSpec(
            ext="vr3_",
            header=[
                "CELL", "rRamp", "pRamp", "mean_rRamp", "pct_sigRamp", "mNormBase", "mNormRamp", "pRampMag",
                "bMainNorm", "b0", "b1", "b0L", "b0H", "b1L", "b1H",
            ],
            summary="ramping_fp_v3.dat",
        ),
        ResultSpec(
            ext="tp_",
            header=[
                "CELL", "mT1_MEAN_PEAK", "mT2_MEAN_PEAK", "mT3_MEAN_PEAK", "mT4_MEAN_PEAK", "mT1_NB_RAMP", "mT2_NB_RAMP",
                "mT3_NB_RAMP", "semT1_NB_RAMP", "semT2_NB_RAMP", "semT3_NB_RAMP", "sPeak1", "sPeak2", "sPeak3", "vPeak1",
                "vPeak2", "vPeak3", "rTELE_NB_RAMP", "pTELE_NB_RAMP", "MC12_NB_RAMP", "MC13_NB_RAMP", "MC23_NB_RAMP",
                "pT1_REF_NB_RAMP", "pT2_REF_NB_RAMP", "pT3_REF_NB_RAMP", "mT1_NB_BASE", "mT2_NB_BASE", "mT3_NB_BASE",
                "semT1_NB_BASE", "semT2_NB_BASE", "semT3_NB_BASE", "rTELE_NB_BASE", "pTELE_NB_BASE", "MC12_NB_BASE",
                "MC13_NB_BASE", "MC23_NB_BASE", "pT1_REF_NB_BASE", "pT2_REF_NB_BASE", "pT3_REF_NB_BASE",
                "mT1_NB_PRETELE", "mT2_NB_PRETELE", "mT3_NB_PRETELE", "semT1_NB_PRETELE", "semT2_NB_PRETELE",
                "semT3_NB_PRETELE", "rTELE_NB_PRETELE", "pTELE_NB_PRETELE", "MC12_NB_PRETELE", "MC13_NB_PRETELE",
                "MC23_NB_PRETELE",
            ],
            summary="teleport_summary_v11.dat",
        ),
        ResultSpec(
            ext="tpp_",
            header=[
                "CELL", "mT1_MEAN_PEAK", "mT2_MEAN_PEAK", "mT3_MEAN_PEAK", "mT4_MEAN_PEAK", "mT1_PEAK", "mT2_PEAK",
                "mT3_PEAK", "mT4_PEAK", "semT1_PEAK", "semT2_PEAK", "semT3_PEAK", "semT4_PEAK", "pT1_REF_PEAK",
                "pT2_REF_PEAK", "pT3_REF_PEAK", "pT4_REF_PEAK", "pDIFF_PEAK", "MC_PEAK1", "MC_PEAK2", "MC_PEAK3",
                "MC_PEAK4", "MC_PEAK5", "MC_PEAK6", "mT1_NB_RAMP", "mT2_NB_RAMP", "mT3_NB_RAMP", "semT1_NB_RAMP",
                "semT2_NB_RAMP", "semT3_NB_RAMP", "pT1_REF_NB_RAMP", "pT2_REF_NB_RAMP", "pT3_REF_NB_RAMP",
                "pDIFF_NB_RAMP", "rTELE_NB_RAMP", "pTELE_NB_RAMP", "MC12_NB_RAMP", "MC13_NB_RAMP", "MC23_NB_RAMP",
                "mT1_NB_BASE", "mT2_NB_BASE", "mT3_NB_BASE", "mT4_NB_BASE", "semT1_NB_BASE", "semT2_NB_BASE",
                "semT3_NB_BASE", "semT4_NB_BASE", "rTELE_NB_BASE", "pTELE_NB_BASE", "MC_NB_BASE1", "MC_NB_BASE2",
                "MC_NB_BASE3", "MC_NB_BASE4", "MC_NB_BASE5", "MC_NB_BASE6", "pT1_REF_NB_BASE", "pT2_REF_NB_BASE",
                "pT3_REF_NB_BASE", "pT4_REF_NB_BASE", "mT1_NB_PRETELE", "mT2_NB_PRETELE", "mT3_NB_PRETELE",
                "semT1_NB_PRETELE", "semT2_NB_PRETELE", "semT3_NB_PRETELE", "rTELE_NB_PRETELE", "pTELE_NB_PRETELE",
                "MC12_NB_PRETELE", "MC13_NB_PRETELE", "MC23_NB_PRETELE",
            ],
            summary="teleport_pause_summary_v12.dat",
        ),
        ResultSpec(
            ext="ss_",
            header=[
                "CELL", "mT1", "mT2", "mT3", "semT1", "semT2", "semT3", "pDiff", "mSIT1", "mSIT2", "mSIT3", "semSIT1",
                "semSIT2", "semSIT3", "pSIDiff", "rSpd_Rsp", "pSpd_Rsp", "MC12_SIG", "MC13_SIG", "MC23_SIG",
            ],
            summary="spd_v3.dat",
        ),
        ResultSpec(
            ext="fr_",
            header="CELL VStim Cue500 CueOn_RewOn Rew500 ITI BefMoveOnTI AftMoveOnTI BefMoveOnITI AftMoveOnITI "
            "Cue2000 Rew2000 UnexpRew2000 BaseLine",
            summary="fr_norm.dat",
        ),
        ResultSpec(ext="tm_", header=["CELL", "TP1", "TP2", "TP3", "TP1_N", "TP2_N", "TP3_N", "dT"], summary="model_teleport_v2.dat"),
        ResultSpec(
            ext="rs_",
            header=[
                "CELL", "mSPD1", "mSPD2", "mSPD_TOT", "pDIFF_SPD", "mANT_LICK1", "mANT_LICK2", "mANT_LICK_TOT",
                "pDIFF_ANT_LICK", "mPOST_LICK1", "mPOST_LICK2", "mPOST_LICK_TOT", "pDIFF_POST_LICK",
            ],
            summary="var_rew_beh.dat",
        ),
        ResultSpec(
            ext="rsn_",
            header="CELL mRamp1_MIN_BASE mRamp2_MIN_BASE mRamp1_BASE mRamp2_BASE mT1 mT2 mT1_MIN_BASE mT2_MIN_BASE "
            "mT1_BASE mT2_BASE",
            summary="fr_rewsz.dat",
        ),
        ResultSpec(
            ext="rsz_",
            header="CELL mRampS_minBase mRampB_minBase semRampS_minBase semRampB_minBase pRamp_minBase mTeleS_minBase "
            "mTeleB_minBase semTeleS_minBase semTeleB_minBase pTele_minBase mSumS_minBase mSumB_minBase "
            "semSumS_minBase semSumB_minBase pSum_minBase mRampS_nb_Base mRampB_nb_Base semRampS_nb_Base "
            "semRampB_nb_Base pRamp_nb_Base mTeleS_nb_Base mTeleB_nb_Base semTeleS_nb_Base semTeleB_nb_Base "
            "pTele_nb_Base mSumS_nb_Base mSumB_nb_Base semSumS_nb_Base semSumB_nb_Base pSum_nb_Base",
            summary="ramping_var_rew.dat",
        ),
        ResultSpec(ext="ph_", header="CELL MU SIGMA SPEC1 SPEC2 SPEC3 SPEC4 SPEC5 SPEC6 SPEC7", summary="fp_info.dat"),
        ResultSpec(
            ext="h_",
            header="CELL TargArea AP ML Z",
            summary=DATA_ROOT + r"Analysis\fiber_position_summary.dat",
        ),
        ResultSpec(
            ext="sreg_",
            header=[
                "CELL", "B1", "B2", "B3", "B4", "B1L", "B2L", "B3L", "B4L", "B1U", "B2U", "B3U", "B4U", "STATS1",
                "STATS2", "STATS3", "STAT4",
            ],
            summary="spd_regress.dat",
        ),
    ]
    pop = load_population_data(mon_of_interest, session_of_interest, results, analysis_root=ANALYSIS_ROOT)

    # --- load table data (tuning curves) ------------------------------------
    tc_specs = [
        TuningCurveSpec(ext=".mat", summary="trial_data", mat_info="one_time_params"),
        TuningCurveSpec(ext=".mat", summary="trial_data", mat_info="params"),
        TuningCurveSpec(ext=".mat", summary="trial_data", mat_info="tr"),
        TuningCurveSpec(ext=".mat", summary="trial_data", mat_info="trial_data"),
    ]
    tc = load_tuning_curves_5key(mon_of_interest, session_of_interest, tc_specs, analysis_root=DATA_ROOT + "Analysis")

    # DistributeNeuronMap.m: a confirmed no-op for this config -- see
    # match_neuron_5key's docstring. Not called.
    pop, tc = match_neuron_5key(pop, tc)

    # --- pre-filter aPD data --------------------------------------------------
    bV = is_uk_member(pop.apd[:, :5], neuron_behavior_filt)
    pop = PopulationData(apd=pop.apd[bV, :], colname=pop.colname, col=pop.col, col2res=pop.col2res)

    # --- quick add of values from psths --------------------------------------
    apd = pop.apd
    bALL = np.ones(apd.shape[0], dtype=bool)
    bBeh = (apd[:, 3] == -1) & (apd[:, 4] == -1)
    bNeuron = ~bBeh
    bVR = is_uk_member(apd[:, :5], get_datanames(tD, "VR_")[0])
    bBM = is_uk_member(apd[:, :5], get_datanames(tD, "BM_")[0])
    bCTRL = is_uk_member(apd[:, :5], get_datanames(tD, "CTRL")[0])
    bVRTRAINING = is_uk_member(apd[:, :5], sorted(set(get_datanames(tD, "VR_DAY")[0]) - set(get_datanames(tD, "VR_LASTDAY")[0])))
    bBMTRAINING = is_uk_member(apd[:, :5], sorted(set(get_datanames(tD, "BM_DAY")[0]) - set(get_datanames(tD, "BM_LASTDAY")[0])))

    bGFP = is_uk_member(apd[:, :5], GFP_FILT)

    bVRD1 = is_uk_member(apd[:, :5], get_datanames(tD, ["VR_DAY1"])[0])
    bVRD2 = is_uk_member(apd[:, :5], get_datanames(tD, ["VR_DAY2"])[0])
    bVRD3 = is_uk_member(apd[:, :5], get_datanames(tD, ["VR_DAY3"])[0])
    bVRDL = is_uk_member(apd[:, :5], get_datanames(tD, ["VR_LASTDAY"])[0])

    bBMD1 = is_uk_member(apd[:, :5], get_datanames(tD, ["BM_DAY1"])[0])
    bBMD2 = is_uk_member(apd[:, :5], get_datanames(tD, ["BM_DAY2"])[0])
    bBMD3 = is_uk_member(apd[:, :5], get_datanames(tD, ["BM_DAY3"])[0])
    bBMDL = is_uk_member(apd[:, :5], get_datanames(tD, ["BM_LASTDAY"])[0])

    # GET_TRAINING_DAYS + add_pcd_col's net effect: extend apd directly
    # (add_pcd_col.m itself is MATLAB evalin/assignin ambient-workspace
    # column injection -- a permanent language-level gap, not ported;
    # see CLAUDE.md).
    d_vr_start, d_vr_end, d_bm_start, d_bm_end = get_training_days(pop, tD, bVR, bBM)
    new_cols = np.column_stack([d_vr_start, d_vr_end, d_bm_start, d_bm_end])
    new_names = ["VRTrStart", "VRTrEnd", "BMTrStart", "BMTrEnd"]
    apd = np.hstack([apd, new_cols])
    colname = pop.colname + new_names
    col = dict(pop.col)
    for i, name in enumerate(new_names):
        col[name] = pop.apd.shape[1] + i
    col2res = np.concatenate([pop.col2res, np.full(4, -1)])
    pop = PopulationData(apd=apd, colname=colname, col=col, col2res=col2res)

    # --- load psths -----------------------------------------------------------
    MICE = mon_of_interest

    def _load_and_filter(fname: str, uk_filt) -> dict:
        fpaths = [f"{ANALYSIS_ROOT}{int(mid)}\\{fname}" for mid in MICE]
        raw = load_psth_fpaths(fpaths)
        combined = {name: dict_to_psth(d) for name, d in raw.items()}
        # real files' `event` field is a MATLAB table scipy can't read (see
        # EVENT_SIDECAR_ROOT's docstring above) -- patch in the sidecar
        # export when one exists for this file, so event lines (e.g.
        # RewOn) render the same as MATLAB downstream.
        sidecar_events = _load_event_sidecars(fname, MICE)
        for name, ev in sidecar_events.items():
            if name in combined and ev:
                combined[name].event = ev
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

    loc_VStimOn = _load_and_filter("loc_VStimOn.mat", neuron_behavior_filt[:, :3])
    lick_VStimOn = _load_and_filter("lick_VStimOn.mat", neuron_behavior_filt[:, :3])
    neuron_VStimOn = _load_and_filter("neuron_ab_VStimOn.mat", neuron_behavior_filt)

    phmtry_sum = _load_and_filter("photometry_signal_summary.mat", neuron_behavior_filt)

    # transfer behavior results to neurons
    pop = transfer_beh_to_neurons(pop, bBeh)

    # --- population PSTHs for each protocol, averaged across animals --------
    axes_by_row: list = [[], [], []]

    figs1, axes1, _avg1, _p1 = plot_mpsths_table(
        tD, list(data_tags[0:19]), lick_LocOnV, loc_LocOnV, neuron_LocOnV,
        n_col=4, n_row=1, event_header=["RewOn"], check_ginfo=False, individual_psths=False,
    )
    figs2, axes2, _avg2, _p2 = plot_mpsths_table(
        tD, list(data_tags[21:]), lick_LocOnV, loc_LocOnV, neuron_LocOnV,
        n_col=4, n_row=1, event_header=["RewOn"], check_ginfo=False, individual_psths=False,
    )
    for row in range(3):
        axes_by_row[row].extend(axes1[row, :].tolist())
        axes_by_row[row].extend(axes2[row, :].tolist())

    for lim, row_axes in zip([LIM_LICK, LIM_SPD, LIM_PM], axes_by_row):
        for ax in row_axes:
            if ax is not None:
                ax.set_ylim(lim)

    # test call
    figs3, axes3, _avg3, _p3 = plot_mpsths_table(
        tD, [data_tags[-3]], lick_LocOnV, loc_LocOnV, neuron_LocOnV,
        n_col=4, n_row=1, event_header=["RewOn"], check_ginfo=False,
    )

    # --- lines 434-509 of the real script (3D fiber-position/histology
    # plots) are explicitly OUT OF SCOPE -- see module docstring.
    print("Stopping here: lines 434-509 (3D histology plots) are out of scope.")

    return pop, tc, {
        "tD": tD, "data_tags": data_tags, "all_dataname": all_dataname,
        "bALL": bALL, "bBeh": bBeh, "bNeuron": bNeuron, "bVR": bVR, "bBM": bBM, "bCTRL": bCTRL,
        "bVRTRAINING": bVRTRAINING, "bBMTRAINING": bBMTRAINING, "bGFP": bGFP,
        "bVRD1": bVRD1, "bVRD2": bVRD2, "bVRD3": bVRD3, "bVRDL": bVRDL,
        "bBMD1": bBMD1, "bBMD2": bBMD2, "bBMD3": bBMD3, "bBMDL": bBMDL,
        "figs": figs1 + figs2 + figs3, "axes_by_row": axes_by_row,
    }


if __name__ == "__main__":
    main()
