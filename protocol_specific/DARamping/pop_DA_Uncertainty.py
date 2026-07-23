# Port of Z:\km_lab\km_internal\protocol_specific\DARamping\pop_DA_Uncertainty.m,
# lines 1-257 -- everything up to the real script's own `return;` at line
# 258 (commented "return here for now % 7/23/2026 HRK" by the script's
# author), which marks lines 260+ (a StateValue batch_run call and an
# unrelated brightness-multiplier demo plot) as currently-dead code in
# real MATLAB too.
#
# Also out of scope, matching this project's already-established
# precedent (see CLAUDE.md):
#   - Lines 117-154 (3D fiber-position/histology plots: plot_histology_3D,
#     plot_histology_coronal_projection, mBRAIN_AREA) -- same
#     anatomical-visualization subsystem excluded from the DARamping
#     round, no PSTH/population data involved.
#   - Lines 160-164 (plot_mpsth_xneuron(...,'plot_type','both') and
#     plot_mpsth_xneuron_trials) -- CLAUDE.md already documents this
#     exact line as the real caller of plot_mpsth_xneuron's 'both'
#     branch, deferred since it needs plot_timecourse's use_this_psth
#     raster-reuse path (out of scope from the plot_timecourse.py round).
#
# Mirrors the MATLAB script's variable names/section order where
# practical so it can be diffed against the .m source directly.
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from scipy.io import loadmat

sys.path.insert(0, str(Path(__file__).parent))
from libbigtable.tabular_dataset import get_datanames, load_tabular_dataset_info
from libpopulation.grouping import cols2grp
from libpopulation.plotting import _atitle, plot_barpair
from libtimeseries.plot_timecourse import shade_plot
from libtimeseries.population import filter_psth, plot_mpsths
from libtimeseries.psth2rate import mpsths2rate
from libtimeseries.psth_io import dict_to_psth, load_all_psths, load_psth_fpaths
from libutil.fullfact_vararg import fullfact_vararg

# --- EXP_ROOT equivalents ---------------------------------------------------
# No VirMEn_Def/EXP_ROOT equivalent -- lab-network path-resolution
# infrastructure, same category already excluded elsewhere in this port.
# Real values confirmed via the MATLAB MCP tool.
REPO_ROOTS = {
    "HyungGoo2": "Z:\\UchidaLab_repos\\HyungGoo2\\Analysis\\",
    "Aleeza": "Z:\\UchidaLab_repos\\Aleeza\\Analysis\\",
}
DATA_ROOT = "Z:\\UchidaLab_repos\\HyungGoo2\\"
ANALYSIS_ROOT = REPO_ROOTS["HyungGoo2"]

# The real script's cRepoDN literal (line 61): 132 cross-repo datanames
# for the "brightness change (darkening)" analysis -- 55 from the Aleeza
# repo, 77 from HyungGoo2.
C_REPO_DN = [
    "Aleeza_m2028s48r1", "Aleeza_m2028s49r1", "Aleeza_m2028s50r1", "Aleeza_m2028s52r1", "Aleeza_m2028s53r1",
    "Aleeza_m2028s54r1", "Aleeza_m2028s55r1", "Aleeza_m2029s27r1", "Aleeza_m2029s28r1", "Aleeza_m2029s29r1",
    "Aleeza_m2029s30r1", "Aleeza_m2029s31r1", "Aleeza_m2029s32r1", "Aleeza_m2029s33r1", "Aleeza_m2029s34r1",
    "Aleeza_m2029s38r1", "Aleeza_m2029s39r1", "Aleeza_m2029s40r1", "Aleeza_m2029s42r1", "Aleeza_m2029s43r1",
    "Aleeza_m2029s44r1", "Aleeza_m2029s45r1", "Aleeza_m2032s32r1", "Aleeza_m2032s33r1", "Aleeza_m2032s34r1",
    "Aleeza_m2035s23r1", "Aleeza_m2035s24r1", "Aleeza_m2035s25r1", "Aleeza_m2035s26r1", "Aleeza_m2035s27r1",
    "Aleeza_m2035s28r1", "Aleeza_m2037s25r1", "Aleeza_m2037s27r1", "Aleeza_m2037s28r1", "Aleeza_m2037s29r1",
    "Aleeza_m2037s30r1", "Aleeza_m2037s31r1", "Aleeza_m2037s32r1", "Aleeza_m2037s33r1", "Aleeza_m2037s34r1",
    "Aleeza_m2037s35r1", "Aleeza_m2037s39r1", "Aleeza_m2037s40r1", "Aleeza_m2037s41r1", "Aleeza_m2037s43r1",
    "Aleeza_m2037s44r1", "Aleeza_m2037s45r1", "Aleeza_m2039s31r1", "Aleeza_m2039s32r1", "Aleeza_m2039s33r1",
    "Aleeza_m2039s34r1", "Aleeza_m2039s35r1", "Aleeza_m2039s37r1", "Aleeza_m2039s41r1", "Aleeza_m2039s42r1",
    "Aleeza_m2039s44r1", "Aleeza_m2039s45r1", "Aleeza_m2039s46r1", "Aleeza_m2039s47r1", "HyungGoo2_m213s47r1",
    "HyungGoo2_m213s48r1", "HyungGoo2_m213s49r1", "HyungGoo2_m213s50r1", "HyungGoo2_m213s51r1",
    "HyungGoo2_m213s52r1", "HyungGoo2_m213s53r1", "HyungGoo2_m219s35r1", "HyungGoo2_m219s36r1",
    "HyungGoo2_m219s37r1", "HyungGoo2_m219s40r1", "HyungGoo2_m219s41r1", "HyungGoo2_m223s32r1",
    "HyungGoo2_m223s33r1", "HyungGoo2_m223s34r1", "HyungGoo2_m223s35r1", "HyungGoo2_m224s47r1",
    "HyungGoo2_m224s48r1", "HyungGoo2_m226s42r1", "HyungGoo2_m226s43r1", "HyungGoo2_m226s44r1",
    "HyungGoo2_m227s38r1", "HyungGoo2_m227s39r1", "HyungGoo2_m227s40r1", "HyungGoo2_m227s41r1",
    "HyungGoo2_m228s36r1", "HyungGoo2_m228s37r1", "HyungGoo2_m228s38r1", "HyungGoo2_m228s39r1",
    "HyungGoo2_m229s35r1", "HyungGoo2_m229s36r1", "HyungGoo2_m229s37r1", "HyungGoo2_m229s38r1",
    "HyungGoo2_m230s36r1", "HyungGoo2_m230s37r1", "HyungGoo2_m230s38r1", "HyungGoo2_m230s39r1",
    "HyungGoo2_m231s40r1", "HyungGoo2_m231s41r1", "HyungGoo2_m231s42r1", "HyungGoo2_m231s43r1",
    "HyungGoo2_m232s33r1", "HyungGoo2_m232s34r1", "HyungGoo2_m232s35r1", "HyungGoo2_m232s36r1",
    "HyungGoo2_m233s38r1", "HyungGoo2_m233s39r1", "HyungGoo2_m233s40r1", "HyungGoo2_m233s41r1",
    "HyungGoo2_m234s12r1", "HyungGoo2_m234s12r2", "HyungGoo2_m234s16r1", "HyungGoo2_m234s18r1",
    "HyungGoo2_m234s18r2", "HyungGoo2_m234s20r1", "HyungGoo2_m234s21r1", "HyungGoo2_m234s22r1",
    "HyungGoo2_m234s23r1", "HyungGoo2_m235s12r1", "HyungGoo2_m235s12r2", "HyungGoo2_m235s16r1",
    "HyungGoo2_m235s18r1", "HyungGoo2_m235s18r2", "HyungGoo2_m235s20r1", "HyungGoo2_m235s22r1",
    "HyungGoo2_m235s23r1", "HyungGoo2_m236s19r1", "HyungGoo2_m236s20r1", "HyungGoo2_m236s21r1",
    "HyungGoo2_m236s22r1", "HyungGoo2_m236s23r1", "HyungGoo2_m236s24r1", "HyungGoo2_m236s25r1",
]


# As with the DARamping round, real psth .mat files store `event` as a
# MATLAB `table` (an MCOS class) that no Python .mat reader can
# deserialize -- see protocol_general/save_event_info.m. Unlike that
# earlier round, this task's instructions explicitly say not to write
# anything to Z:\, so these sidecars (generated the same way, read-only
# from Z:\ via the MATLAB MCP tool) are saved in the repo instead of
# alongside their source files. mpsths2rate's `'RewOn'` trigger calls
# below are not just cosmetic here -- they're load-bearing for the
# quantification section (rBefRew/rRewBase/rRew), so this round needed
# them from the start rather than as a follow-up refinement.
EVENT_SIDECAR_ROOT = Path(__file__).parent / "event_sidecars"


def _load_event_sidecars_cross_repo(repo_dnames, fname: str) -> dict:
    """Load <fname>_eventinfo.mat sidecars (see EVENT_SIDECAR_ROOT above)
    for a list of 'Repo_dataname' strings (matching load_all_psths'
    input convention), returning {dataname: {event_header_name:
    array[n_grp]}}."""
    base = Path(fname).stem
    seen_files: set[Path] = set()
    out: dict = {}
    for repo_dname in repo_dnames:
        repo, dname = repo_dname.split("_", 1)
        mid = int(dname[1 : dname.index("s")])
        sidecar_path = EVENT_SIDECAR_ROOT / repo / str(mid) / f"{base}_eventinfo.mat"
        if sidecar_path in seen_files or not sidecar_path.exists():
            continue
        seen_files.add(sidecar_path)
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
    # --- load Rev1 tabular dataset -------------------------------------------
    tD_rev1 = load_tabular_dataset_info(
        DATA_ROOT + r"BatchFiles\StateValue_batch - DARampingRev1_20200429.tsv"
    )
    all_dataname, mon_of_interest, _ = get_datanames(tD_rev1, "all")
    MICE = [int(m) for m in mon_of_interest]

    neuron_behavior_filt = np.array([[np.nan, np.nan, np.nan, 0, 1]])

    # --- load psths (data_root: HyungGoo2) -----------------------------------
    def _load_and_filter(fname: str, uk_filt) -> dict:
        fpaths = [f"{ANALYSIS_ROOT}{mid}\\{fname}" for mid in MICE]
        raw = load_psth_fpaths(fpaths)
        combined = {name: dict_to_psth(d) for name, d in raw.items()}
        filt_in, _ = filter_psth(combined, list(all_dataname), uk_filt)
        return filt_in

    lick_RewOn = _load_and_filter("lick_ab_RewOn.mat", neuron_behavior_filt[:, :3])
    loc_RewOn = _load_and_filter("loc_ab_RewOn.mat", neuron_behavior_filt[:, :3])
    neuron_RewOn = _load_and_filter("neuron_ab_RewOn.mat", neuron_behavior_filt)

    loc_LocOnV = _load_and_filter("loc_ab_LocOnV.mat", neuron_behavior_filt[:, :3])
    lick_LocOnV = _load_and_filter("lick_ab_LocOnV.mat", neuron_behavior_filt[:, :3])
    neuron_LocOnV = _load_and_filter("neuron_ab_LocOnV.mat", neuron_behavior_filt)

    loc_VStimOn = _load_and_filter("loc_ab_VStimOn.mat", neuron_behavior_filt[:, :3])
    lick_VStimOn = _load_and_filter("lick_ab_VStimOn.mat", neuron_behavior_filt[:, :3])
    neuron_VStimOn = _load_and_filter("neuron_ab_VStimOn.mat", neuron_behavior_filt)

    # --- VR_CLOOP_REP2 exploratory analysis ----------------------------------
    dn, _, _ = get_datanames(tD_rev1, "VR_CLOOP_REP2")
    ft_neuron_VStimOn, _ = filter_psth(neuron_VStimOn, list(dn))

    import matplotlib.pyplot as plt

    fig_vstim, ax_vstim = plt.subplots(figsize=(5, 4))
    plot_mpsths(ft_neuron_VStimOn, ax=ax_vstim, event_header="RewOn", individual_psths=True)

    r_base = mpsths2rate(ft_neuron_VStimOn, 0, [-1, 0])
    r_vstim_on = mpsths2rate(ft_neuron_VStimOn, 0, [1, 2])
    fig_vstim_bar, ax_vstim_bar = plt.subplots(figsize=(4, 4))
    plot_barpair(np.hstack([r_base, r_vstim_on]), ax=ax_vstim_bar)

    # --- brightness change (darkening) analysis ------------------------------
    lick_LocOnV_rep = {k: dict_to_psth(v) for k, v in load_all_psths(C_REPO_DN, "lick_ab_LocOnV.mat", REPO_ROOTS).items()}
    loc_LocOnV_rep = {k: dict_to_psth(v) for k, v in load_all_psths(C_REPO_DN, "loc_ab_LocOnV.mat", REPO_ROOTS).items()}
    neuron_LocOnV_rep = {k: dict_to_psth(v) for k, v in load_all_psths(C_REPO_DN, "neuron_ab_LocOnV.mat", REPO_ROOTS).items()}
    neuron_RewOn_rep = {k: dict_to_psth(v) for k, v in load_all_psths(C_REPO_DN, "neuron_ab_RewOn.mat", REPO_ROOTS).items()}

    for name, ev in _load_event_sidecars_cross_repo(C_REPO_DN, "neuron_ab_LocOnV.mat").items():
        if name in neuron_LocOnV_rep and ev:
            neuron_LocOnV_rep[name].event = ev
    for name, ev in _load_event_sidecars_cross_repo(C_REPO_DN, "neuron_ab_RewOn.mat").items():
        if name in neuron_RewOn_rep and ev:
            neuron_RewOn_rep[name].event = ev

    # filter psths to make a publishable subset -- exc 223 226 227 229 230
    filt_dasensor = fullfact_vararg([213, 219, 231, 232, 233, 234, 235, 236, 2029, 2035, 2037, 2039], [np.nan], [np.nan], [0], [1])
    nfilt_neuron = filt_dasensor
    nfilt_beh = nfilt_neuron.copy()
    nfilt_beh[:, 3] = np.nan
    nfilt_beh[:, 4] = np.nan

    ft_lick_LocOnV, _ = filter_psth(lick_LocOnV_rep, nfilt_beh)
    ft_loc_LocOnV, _ = filter_psth(loc_LocOnV_rep, nfilt_beh)
    ft_neuron_LocOnV, _ = filter_psth(neuron_LocOnV_rep, nfilt_neuron)
    ft_neuron_RewOn, _ = filter_psth(neuron_RewOn_rep, nfilt_neuron)

    per_subject = 1

    fig_pop, axes_pop = plt.subplots(2, 2, figsize=(10, 8))
    axes_pop_flat = axes_pop.ravel()

    avg_lick_LocOnV, ft_lick_LocOnV_h = plot_mpsths(
        ft_lick_LocOnV, ax=axes_pop_flat[0], individual_psths=False, check_ginfo=True,
        per_subject=per_subject, event_header="RewOn",
    )
    _atitle(axes_pop_flat[0], "Lick")
    axes_pop_flat[0].set_ylabel("Lick rate (licks/s)")

    avg_loc_LocOnV, ft_loc_LocOnV_h = plot_mpsths(
        ft_loc_LocOnV, ax=axes_pop_flat[1], individual_psths=False, check_ginfo=True,
        per_subject=per_subject, event_header="RewOn",
    )
    _atitle(axes_pop_flat[1], "Locomotion")
    axes_pop_flat[1].set_ylabel("Speed (cm/s)")

    avg_neuron_LocOnV, ft_neuron_LocOnV_h = plot_mpsths(
        ft_neuron_LocOnV, ax=axes_pop_flat[2], individual_psths=False, check_ginfo=True,
        per_subject=per_subject, event_header="RewOn",
    )
    _atitle(axes_pop_flat[2], "DA activity")
    axes_pop_flat[2].set_ylabel("DA (zscore)")
    axes_pop_flat[2].set_xlabel("Time from trial start (s)")

    avg_neuron_RewOn, ft_neuron_RewOn_h = plot_mpsths(
        ft_neuron_RewOn, ax=axes_pop_flat[3], individual_psths=False, check_ginfo=True,
        per_subject=per_subject, event_header="RewOn",
    )
    _atitle(axes_pop_flat[3], "DA activity")
    axes_pop_flat[3].set_ylabel("DA (zscore)")
    axes_pop_flat[3].set_xlabel("Time from RewOn (s)")

    # --- lines 117-154 (3D fiber-position/histology plots) and lines
    # 160-164 (plot_mpsth_xneuron 'both'/trial-to-trial) are out of scope
    # -- see module docstring.
    print("Skipping histology (117-154) and plot_mpsth_xneuron 'both'/trials (160-164): out of scope.")

    # --- quantify and perform statistical analyses ---------------------------
    s_mid = [4.4, 4.8]
    s_mid_fast = [2.3, 2.7]
    c_conds = ["Stnd", "Stnd, Drkn", "Fast", "Fast,Drkn"]
    c_epoch = ["Start", "Middle", "BefRew"]

    r_base2 = mpsths2rate(ft_neuron_LocOnV_h, 0, [-1, 0])
    r_loc_on_v = mpsths2rate(ft_neuron_LocOnV_h, 0, [1, 2])
    r_middle = mpsths2rate(ft_neuron_LocOnV_h, 0, s_mid)
    r_middle_fast = mpsths2rate(ft_neuron_LocOnV_h, 0, s_mid_fast)
    r_middle[:, 2:4] = r_middle_fast[:, 2:4]

    # make sure that LocOnV and RewOn psths are the same (set equality,
    # not exact iteration-order equality -- Python dict order isn't
    # load-bearing the way MATLAB's fieldnames() positional order is).
    assert set(ft_neuron_LocOnV_h) == set(ft_neuron_RewOn_h), (
        f"ft_neuron_LocOnV ({len(ft_neuron_LocOnV_h)}) and ft_neuron_RewOn "
        f"({len(ft_neuron_RewOn_h)}) should have the same psths"
    )
    r_bef_rew = mpsths2rate(ft_neuron_RewOn_h, "RewOn", [-0.1, 0])

    v_base, grp_base = cols2grp(r_base2, [1, 2, 3, 4])
    v_loc_on_v, grp_loc = cols2grp(r_loc_on_v, [1, 2, 3, 4])
    v_middle, grp_mid = cols2grp(r_middle, [1, 2, 3, 4])
    v_ref_rew, grp = cols2grp(r_bef_rew, [1, 2, 3, 4])
    v_all_epoch = np.column_stack([v_loc_on_v, v_middle, v_ref_rew])

    fig_quant, axes_quant = plt.subplots(2, 5, figsize=(22, 8))
    axq = axes_quant.ravel()

    plot_mpsths(ft_neuron_LocOnV_h, ax=axq[0], event_header="RewOn")
    shade_plot(axq[0], s_mid)
    shade_plot(axq[0], s_mid_fast)
    # axq[1] intentionally unused, matching real MATLAB's empty gna() panel

    plot_barpair(r_middle, ax=axq[2])
    axq[2].set_xticks(range(1, 5))
    axq[2].set_xticklabels(c_conds, rotation=45)
    axq[2].set_xlabel("Condition")
    axq[2].set_ylabel("DA (z)")
    axq[2].set_title("Middle")

    plot_barpair(r_bef_rew, ax=axq[3])
    axq[3].set_xticks(range(1, 5))
    axq[3].set_xticklabels(c_conds, rotation=45)
    axq[3].set_xlabel("Condition")
    axq[3].set_ylabel("DA (z)")
    axq[3].set_title("BefRew")

    r_rew_base = mpsths2rate(ft_neuron_LocOnV_h, "RewOn", [0, 0.1])
    r_rew = mpsths2rate(ft_neuron_LocOnV_h, "RewOn", [0, 2])
    r_rew = r_rew - r_rew_base
    plot_barpair(r_rew[:, 0:2], ax=axq[4])
    axq[4].set_ylabel(r"$\Delta F/F$ change")
    _atitle(axq[4], "Stnd")

    plot_barpair(r_rew[:, 2:4], ax=axq[5])
    axq[5].set_ylabel(r"$\Delta F/F$ change")
    _atitle(axq[5], "Fast speed")

    for i_grp, (panel, title) in enumerate(
        zip(axq[6:10], ["Standard", "Standard, darkening", "Fast", "Fast, darkening"]), start=1
    ):
        plot_barpair(v_all_epoch[grp == i_grp, :], ax=panel)
        panel.set_xticks(range(1, 4))
        panel.set_xticklabels(c_epoch, rotation=45)
        panel.set_xlabel("Epoch")
        panel.set_ylabel("DA (z)")
        panel.set_title(title)

    # --- filter neurons with more than 4 groups -------------------------------
    # inline equivalent of real MATLAB's eval_psths(neuron_LocOnV,
    # 'psth = size(psth.mean, 1)') + structfun(@(x) x, a) + filter_psth(...,
    # b > 4) -- eval_psths itself (MATLAB eval()-based dynamic code
    # execution against each psth) is a permanent language-gap utility not
    # ported, same category as add_pcd_col.m elsewhere in this project;
    # this one-off computation is simple enough to inline directly.
    n_grp_per_psth = np.array([p.mean.shape[0] for p in neuron_LocOnV_rep.values()])
    b_many_grp = n_grp_per_psth > 4
    ft_many_grp, _ = filter_psth(neuron_LocOnV_rep, b_many_grp)
    fig_many_grp, ax_many_grp = plt.subplots(figsize=(5, 4))
    plot_mpsths(ft_many_grp, ax=ax_many_grp)

    # --- real script's own `return;` (line 258, "return here for now") --
    # lines 260+ (a StateValue batch_run call and an unrelated
    # brightness-multiplier demo plot) are dead code even in real MATLAB.
    print("Stopping here: matches the real script's own `return;` at line 258.")

    return {
        "MICE": MICE, "all_dataname": all_dataname,
        "lick_RewOn": lick_RewOn, "loc_RewOn": loc_RewOn, "neuron_RewOn": neuron_RewOn,
        "loc_LocOnV": loc_LocOnV, "lick_LocOnV": lick_LocOnV, "neuron_LocOnV": neuron_LocOnV,
        "loc_VStimOn": loc_VStimOn, "lick_VStimOn": lick_VStimOn, "neuron_VStimOn": neuron_VStimOn,
        "ft_neuron_VStimOn": ft_neuron_VStimOn,
        "ft_lick_LocOnV": ft_lick_LocOnV_h, "ft_loc_LocOnV": ft_loc_LocOnV_h,
        "ft_neuron_LocOnV": ft_neuron_LocOnV_h, "ft_neuron_RewOn": ft_neuron_RewOn_h,
        "figs": [fig_vstim, fig_vstim_bar, fig_pop, fig_quant, fig_many_grp],
    }


if __name__ == "__main__":
    main()
