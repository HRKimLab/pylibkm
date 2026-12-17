# analyze_state_space expects rsp_tcn as [Time, Cond, Neuron] (swapped from
# PsthMD.mean's [Time, Neuron, Group] -- see CLAUDE.md). Also see CLAUDE.md's
# "Testing / MATLAB parity" section for the zscore ddof=1 / fitgmdist ddof=0
# precision gotchas before touching the normalization or Mahalanobis code.
#
# psth2ss/analyze_state_space_orig/analyze_state_space_tnc/cluster_psths
# are now validated against real MATLAB (demo_analyse_state_space.m's
# real Motion Parallax + probe-recording workflow, see CLAUDE.md's libss
# Scope entry and tests/test_statespace_libss.py). tnc2ss/tcn2tcn/
# tntr2tnc/analyze_state_space_trials/append_tn/inc_update_tnc remain
# unvalidated -- ported ahead of a confirmed real caller at the user's
# explicit request. Treat those specific functions as unverified.
import warnings
from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import pdist
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA


def tcn2ss(tcn: np.ndarray) -> np.ndarray:
    """Port of libss/TCN2ss.m: [Time, Cond, Neuron] -> [(Time*Cond), Neuron].

    Uses Fortran (column-major) order to match MATLAB's `reshape`.
    """
    n_time, n_cond, n_neuron = tcn.shape
    return tcn.reshape(n_time * n_cond, n_neuron, order="F")


def ss2tcn(ss: np.ndarray, n_tcn) -> np.ndarray:
    """Port of libss/ss2TCN.m: [(Time*Cond), Neuron] -> [Time, Cond, Neuron]."""
    return ss.reshape(tuple(n_tcn), order="F")


def tnc2ss(tnc: np.ndarray) -> np.ndarray:
    """Port of libss/TNC2ss.m: [Time, Neuron, Cond] -> [(Time*Cond), Neuron].

    Real MATLAB permutes TNC to TCN (`permute(TNC, [1 3 2])`) then does the
    exact same reshape as `tcn2ss` -- implemented here by reusing it rather
    than duplicating the reshape logic.
    """
    tcn = np.transpose(tnc, (0, 2, 1))  # [Time, Cond, Neuron]
    return tcn2ss(tcn)


def tcn2tcn(rsp_tcn: np.ndarray, *, norm_method: str = "none", smooth_win: int | None = None) -> np.ndarray:
    """Port of libss/TCN2TCN.m: preprocessing (z-score and/or boxcar
    smoothing, both along the Time axis) on a [Time, Cond, Neuron] array.

    `norm_method='zscore'` z-scores each (Cond, Neuron) time series
    independently (MATLAB's `zscore(rspTCN, [], 1)` -- ddof=1, see
    CLAUDE.md's zscore precision note). `smooth_win` applies a `smooth_win`
    -sample boxcar filter along Time, matching MATLAB's `conv2(...,
    sm_kernel, 'same')` with a column kernel -- equivalent to an
    independent 1D 'same'-mode convolution per (Cond, Neuron) column,
    implemented that way here.
    """
    rsp_tcn = np.asarray(rsp_tcn, dtype=float)
    if norm_method == "zscore":
        mu = rsp_tcn.mean(axis=0, keepdims=True)
        sigma = rsp_tcn.std(axis=0, ddof=1, keepdims=True)
        rsp_tcn = (rsp_tcn - mu) / sigma
    elif norm_method != "none":
        raise ValueError(f"Unknown norm method: {norm_method}")

    if smooth_win is not None:
        kernel = np.ones(smooth_win) / smooth_win
        n_time, n_cond, n_neuron = rsp_tcn.shape
        out = np.empty_like(rsp_tcn)
        for i_n in range(n_neuron):
            for i_c in range(n_cond):
                out[:, i_c, i_n] = np.convolve(rsp_tcn[:, i_c, i_n], kernel, mode="same")
        rsp_tcn = out

    return rsp_tcn


def tntr2tnc(rsp_tntr: np.ndarray, gid, *, func=np.nanmean, n_cond: int | None = None) -> np.ndarray:
    """Port of libss/TNTr2TNC.m: average [Time, Neuron, Trial] across trials
    sharing the same 1-based group id -> [Time, Neuron, Cond].

    `func` must accept an `axis` kwarg the same way `np.nanmean` does
    (matches MATLAB's `func(rspTNTr(...), 3)` convention, dimension 3 ->
    `axis=2` here). Groups with no trials are left as all-NaN, matching
    MATLAB's `NaN(...)`-initialized `rspTNC` plus a `warning` (not an
    error) on any missing gid.
    """
    rsp_tntr = np.asarray(rsp_tntr, dtype=float)
    gid = np.asarray(gid).ravel()
    n_time, n_neuron, n_trial = rsp_tntr.shape

    if n_trial != gid.size:
        raise ValueError(f"# of trials ({n_trial}) should match with # of gid ({gid.size})")
    max_gid = int(np.nanmax(gid))
    if max_gid >= 100:
        raise ValueError(f"max gid ({max_gid}) is too large")
    unq_gid = np.unique(gid)
    if not np.array_equal(unq_gid, np.setdiff1d(unq_gid, [])) or np.any(unq_gid < 1) or np.any(unq_gid != unq_gid.astype(int)):
        raise ValueError("gid should be integers of [1:n_group]")
    missing_gids = np.setdiff1d(np.arange(1, max_gid + 1), unq_gid)
    if missing_gids.size:
        warnings.warn(f"some gids are missing: {' '.join(str(int(g)) for g in missing_gids)}")

    n_cond_eff = n_cond if n_cond is not None else max_gid
    rsp_tnc = np.full((n_time, n_neuron, n_cond_eff), np.nan)
    for i_c in range(1, max_gid + 1):
        mask = gid == i_c
        if np.any(mask):
            rsp_tnc[:, :, i_c - 1] = func(rsp_tntr[:, :, mask], axis=2)

    return rsp_tnc


def psth2ss(psths: dict) -> tuple[np.ndarray, np.ndarray, list]:
    """Port of libss/psth2ss.m: convert a `dict[str, Psth]` (this project's
    cPSTH convention) into state-space arrays.

    Uses `Psth.mean` ([Group, Time], this project's non-MD convention --
    real MATLAB's `psth.mean` here is `[nCond, nTime]`, matching exactly).
    Responses above 150 are clipped to 150, same as real MATLAB (its own
    comment: "fix weird responses. Otherwise PCA is dominated by these
    values."). Raises on NaN in `psth.mean`, matching MATLAB's `assert`.

    Returns (ss_rsp [(nTime*nCond), nNeuron], rsp_tcn [nTime, nCond,
    nNeuron], names).
    """
    names = list(psths.keys())
    if not names:
        return np.empty((0, 0)), np.empty((0, 0, 0)), names

    first = psths[names[0]]
    n_cond, n_time = first.mean.shape
    n_neuron = len(names)
    rsp_tcn = np.empty((n_time, n_cond, n_neuron))

    for i_f, name in enumerate(names):
        avg_rsp = np.asarray(psths[name].mean, dtype=float)  # [nCond, nTime]
        if np.any(np.isnan(avg_rsp)):
            raise ValueError(f"psth.mean of {name} contains NaN")
        outlier = avg_rsp > 150
        if np.any(outlier):
            avg_rsp = avg_rsp.copy()
            avg_rsp[outlier] = 150
        rsp_tcn[:, :, i_f] = avg_rsp.T  # [nTime, nCond]

    ss_rsp = tcn2ss(rsp_tcn)
    return ss_rsp, rsp_tcn, names


@dataclass
class TrialBuffer:
    """Explicit-state equivalent of libss/append_TN.m's script-global
    `gPopRsp.TNTr`/`gPopRsp.gids` accumulator. Real MATLAB mutates a global
    struct across repeated calls -- this project doesn't replicate
    ambient-workspace globals (see CLAUDE.md's "Known deviations"); this
    dataclass is threaded through explicitly instead, returned by
    `append_tn` rather than mutated as a side effect of a global."""

    tn_tr: np.ndarray  # [Time, Neuron, max_trial_num]
    gids: np.ndarray  # [max_trial_num], NaN until filled
    trial_index: int = 0


def init_trial_buffer(n_time: int, n_neuron: int, max_trial_num: int = 300) -> TrialBuffer:
    """Port of libss/append_TN.m's `b_init` branch (`init_gPopRsp` in its
    own comment) -- a real function here instead of an inline global-init
    side effect."""
    return TrialBuffer(
        tn_tr=np.zeros((n_time, n_neuron, max_trial_num)),
        gids=np.full(max_trial_num, np.nan),
        trial_index=0,
    )


def append_tn(buf: TrialBuffer, tn: np.ndarray, gid: int) -> TrialBuffer:
    """Port of libss/append_TN.m (minus its `b_init` branch -- see
    `init_trial_buffer`). Mutates and returns `buf` for a fluent call
    style; matches real MATLAB's `assert` on hitting `max_trial_num`."""
    if buf.trial_index + 1 > buf.gids.size:
        raise ValueError(f"trial # ({buf.trial_index}) reached max limit")
    buf.trial_index += 1
    buf.tn_tr[:, :, buf.trial_index - 1] = tn
    buf.gids[buf.trial_index - 1] = gid
    return buf


@dataclass
class WelfordAccumulator:
    """Explicit-state equivalent of libss/inc_update_TNC.m's script-global
    `gPopRsp.TNC`/`M2`/`Var_sample`/`n_numel` -- same rationale as
    `TrialBuffer` above."""

    tnc: np.ndarray  # [Time, Neuron, max_grp_num], running mean
    m2: np.ndarray  # [Time, Neuron, max_grp_num], Welford's M2
    var_sample: np.ndarray  # [Time, Neuron, max_grp_num]
    n_numel: np.ndarray  # [max_grp_num]


def init_welford_accumulator(n_time: int, n_neuron: int, max_grp_num: int) -> WelfordAccumulator:
    """Port of libss/inc_update_TNC.m's `init_n_grp` branch."""
    return WelfordAccumulator(
        tnc=np.zeros((n_time, n_neuron, max_grp_num)),
        m2=np.zeros((n_time, n_neuron, max_grp_num)),
        var_sample=np.zeros((n_time, n_neuron, max_grp_num)),
        n_numel=np.zeros(max_grp_num),
    )


def inc_update_tnc(acc: WelfordAccumulator, tn: np.ndarray, gid: int) -> WelfordAccumulator:
    """Port of libss/inc_update_TNC.m (minus its `init_n_grp` branch -- see
    `init_welford_accumulator`): Welford's online mean/variance update for
    group `gid` (1-based). Mutates and returns `acc`."""
    i = gid - 1
    if gid > acc.tnc.shape[2]:
        raise ValueError(f"gid ({gid}) > size(TNC, 3) ({acc.tnc.shape[2]})")

    acc.n_numel[i] += 1
    delta = tn - acc.tnc[:, :, i]
    acc.tnc[:, :, i] = acc.tnc[:, :, i] + delta / acc.n_numel[i]
    delta2 = tn - acc.tnc[:, :, i]
    acc.m2[:, :, i] = acc.m2[:, :, i] + delta * delta2

    if acc.n_numel[i] > 1:
        acc.var_sample[:, :, i] = acc.m2[:, :, i] / (acc.n_numel[i] - 1)
    else:
        acc.var_sample[:, :, i] = np.nan

    return acc


@dataclass
class StateSpaceResult:
    ss_rsp: np.ndarray  # [(nTime*nCond), nNeuron], normalized
    rspTCN: np.ndarray  # [nTime, nCond, nNeuron], normalized
    tick_time: np.ndarray
    grp_label: list
    mu: np.ndarray  # per-neuron mean used for zscore, [nNeuron]
    sigma: np.ndarray  # per-neuron std used for zscore, [nNeuron]
    pairwise_dist: np.ndarray  # [nTime, nCond*(nCond-1)/2]
    eucl_dist: np.ndarray  # [nTime, nCond], distance from baseline mean
    eucl_dist_trial: np.ndarray | None  # [nTime, nTrial] or None
    mahal_dist: np.ndarray  # [nTime, nCond], squared Mahalanobis distance from baseline Gaussian
    rdm: np.ndarray  # [nCond, nCond] representational dissimilarity matrix (1 - Pearson r)
    pca_coef: np.ndarray  # [nNeuron, nComponents]
    pca_score: np.ndarray  # [(nTime*nCond), nComponents]
    pca_latent: np.ndarray  # [nComponents] eigenvalues (variance)
    pca_explained: np.ndarray  # [nComponents] % variance explained
    pca_mu: np.ndarray  # [nNeuron] mean subtracted before PCA
    ps_score_3d: np.ndarray  # [nTime, nCond, nComponents] reshaped PCA scores
    fig_pop: object = None  # 'Population responses' figure (plot=True)
    ax_traj: object = None  # 'Trajectories in the low-D space' axes (plot=True)


def analyze_state_space(
    rsp_tcn: np.ndarray,
    *,
    norm_method: str = "zscore",
    dist_method: str = "euclidean",
    tick_time=None,
    x_base=(-1.0, 0.0),
    rate_rsp=None,
    ginfo=None,
    grpid=None,
    grp_label=None,
    sampling_rate: float = 100.0,
    mahal_reg: float = 1e-4,
    show_individual: bool = False,
    plot: bool = False,
    traj_cmap=None,
    i_cond=None,
    dim_method: str = "pca",
    neuron_label=None,
    animation=0,
    decode_method: str = "",
) -> StateSpaceResult:
    """Port of the numeric core of libss/analyze_state_space.m.

    GUI-only bits (setfig/subplot/uicontrol/animation) are omitted; see
    `plot3_tcn` and `plot_state_space_diagnostics` for the plotting
    counterparts. Statistical-testing branches from plot_timecourseMD
    (test_diff/roc) are out of scope here too.

    rsp_tcn : array [nTime, nCond, nNeuron], trial-averaged responses
    rate_rsp : optional array [nTime, nNeuron, nTrial], needed for
        Mahalanobis distance (per-trial baseline covariance) and
        eucl_dist_trial.
    grpid : required (with rate_rsp) if ginfo is not given -- 1-based group id
        per trial, aligned with rate_rsp's trial axis.
    plot : draw MATLAB's two figures ('Population responses, norm. by ...'
        via plotting.plot_state_space_population, and the low-D trajectory
        via plot3_tcn); they are returned as `fig_pop`/`ax_traj`. MATLAB
        always draws them; off by default here so numeric callers stay
        figure-free.
    traj_cmap, i_cond : MATLAB's traj_cmap / iCond (colours, and which
        conditions the trajectory plot shows). Used only when plot=True.
    neuron_label, animation, decode_method : accepted and ignored -- MATLAB
        declares them but never reads them in analyze_state_space.m.
    """
    if dim_method != "pca":
        raise NotImplementedError(f"dim_method={dim_method!r}: only 'pca' exists in analyze_state_space.m")
    rsp_tcn = np.asarray(rsp_tcn, dtype=float)
    n_time, n_cond, n_neuron = rsp_tcn.shape

    if ginfo is not None:
        grpid = np.asarray(ginfo.grp_idx)
        grp_label = list(ginfo.unq_grp_label)
    elif grp_label is None:
        grp_label = [f"G{i + 1}" for i in range(n_cond)]

    if tick_time is not None:
        tick_time = np.asarray(tick_time, dtype=float).ravel()
        if tick_time.size != n_time:
            raise ValueError("tick_time size must match rsp_tcn's first dimension")
    else:
        tick_time = (np.arange(1, n_time + 1)) / sampling_rate

    ss_rsp = tcn2ss(rsp_tcn)

    if norm_method == "zscore":
        mu = np.mean(ss_rsp, axis=0)
        # MATLAB's zscore.m normalizes std by N-1 (sample std), not N.
        sigma = np.std(ss_rsp, axis=0, ddof=1)
        sigma_safe = np.where(sigma == 0, 1.0, sigma)
        ss_rsp = (ss_rsp - mu) / sigma_safe
        rsp_tcn = ss2tcn(ss_rsp, (n_time, n_cond, n_neuron))
    elif norm_method == "none":
        mu = np.zeros(n_neuron)
        sigma = np.ones(n_neuron)
    else:
        raise ValueError(f"Unknown norm_method: {norm_method}")

    # pairwise distance between conditions at each timepoint
    pairwise_dist = np.array([pdist(rsp_tcn[i_t, :, :], metric=dist_method) for i_t in range(n_time)])

    # Euclidean distance of each condition's trajectory from its own baseline mean
    b_base = (tick_time >= x_base[0]) & (tick_time < x_base[1])
    m_base = np.mean(rsp_tcn[b_base, :, :], axis=0, keepdims=True)  # [1, nCond, nNeuron]
    v_base_diff = rsp_tcn - m_base
    eucl_dist = np.sqrt(np.sum(v_base_diff**2, axis=2))  # [nTime, nCond]

    eucl_dist_trial = None
    if rate_rsp is not None and show_individual:
        rate_rsp_arr = np.asarray(rate_rsp, dtype=float)
        # single baseline per neuron, averaged across base-time AND all trials
        m_base_trial = np.nanmean(np.nanmean(rate_rsp_arr[b_base, :, :], axis=0), axis=1)  # [nNeuron]
        v_diff_trial = rate_rsp_arr - m_base_trial.reshape(1, -1, 1)
        eucl_dist_trial = np.sqrt(np.nansum(v_diff_trial**2, axis=1))  # [nTime, nTrial]

    # Mahalanobis distance (squared) from a per-condition baseline Gaussian
    mahal_dist = np.full((n_time, n_cond), np.nan)
    if rate_rsp is not None and grpid is not None:
        rate_rsp_arr = np.asarray(rate_rsp, dtype=float)
        grpid = np.asarray(grpid)
        for i_c in range(1, n_cond + 1):
            trial_mask = grpid == i_c
            ss_base = rate_rsp_arr[np.ix_(b_base, np.arange(n_neuron), trial_mask)]
            # stack (baseTime, trial) samples -> [nBaseTime*nTrial, nNeuron]; row order
            # doesn't matter since only mean/cov (permutation-invariant) are used below.
            ss_base = ss_base.transpose(0, 2, 1).reshape(-1, n_neuron)
            if ss_base.shape[0] <= ss_base.shape[1]:
                continue
            # fitgmdist drops rows containing NaN (e.g. a trial whose baseline
            # window starts before the recording) -- do the same before fitting.
            ss_base = ss_base[~np.isnan(ss_base).any(axis=1)]
            mu_g = np.mean(ss_base, axis=0)
            # fitgmdist's single-component MLE covariance is normalized by N
            # (biased/population estimator), not N-1.
            cov_g = np.cov(ss_base, rowvar=False, ddof=0) + mahal_reg * np.eye(n_neuron)
            cov_inv = np.linalg.inv(cov_g)
            resid = rsp_tcn[:, i_c - 1, :] - mu_g
            mahal_dist[:, i_c - 1] = np.einsum("ti,ij,tj->t", resid, cov_inv, resid)

    # representational dissimilarity matrix (1 - Pearson correlation) between conditions
    # each column iC is rspTCN[:, iC, :] flattened time-fastest (matches MATLAB's tmp(:))
    mtx = rsp_tcn.transpose(0, 2, 1).reshape(n_time * n_neuron, n_cond, order="F")
    rho = np.corrcoef(mtx, rowvar=False)
    rdm = np.atleast_2d(1 - rho)  # MATLAB corr gives 1x1 for one condition

    # PCA on the combined [(time*cond) x neuron] response
    n_components = min(ss_rsp.shape)
    pca = PCA(n_components=n_components)
    pca_score = pca.fit_transform(ss_rsp)
    pca_coef = pca.components_.T
    pca_latent = pca.explained_variance_
    pca_explained = pca.explained_variance_ratio_ * 100
    pca_mu = pca.mean_

    n_pc = pca_score.shape[1]
    ps_score_3d = pca_score.reshape(n_time, n_cond, n_pc, order="F")

    if traj_cmap is not None and np.asarray(traj_cmap).shape[0] != n_cond:
        raise ValueError("# of traj_cmap should match with # of groups")
    if grp_label is not None and len(grp_label) != n_cond:
        raise ValueError("# of grp_label should match with # of groups")

    res = StateSpaceResult(
        ss_rsp=ss_rsp,
        rspTCN=rsp_tcn,
        tick_time=tick_time,
        grp_label=grp_label,
        mu=mu,
        sigma=sigma,
        pairwise_dist=pairwise_dist,
        eucl_dist=eucl_dist,
        eucl_dist_trial=eucl_dist_trial,
        mahal_dist=mahal_dist,
        rdm=rdm,
        pca_coef=pca_coef,
        pca_score=pca_score,
        pca_latent=pca_latent,
        pca_explained=pca_explained,
        pca_mu=pca_mu,
        ps_score_3d=ps_score_3d,
    )
    if plot:
        from .plotting import plot3_tcn, plot_state_space_population

        res.fig_pop = plot_state_space_population(res, traj_cmap=traj_cmap, norm_method=norm_method)
        ic = np.arange(n_cond) if i_cond is None else np.asarray(i_cond)
        res.ax_traj = plot3_tcn(
            ps_score_3d[:, ic, :3], tick_time=tick_time, grp_label=[grp_label[i] for i in ic],
            traj_cmap=None if traj_cmap is None else np.asarray(traj_cmap)[ic], view_info=2,
        )
    return res


def analyze_state_space_trials(rsp_tntr: np.ndarray, gid, **kwargs) -> StateSpaceResult:
    """Port of libss/analyze_state_space_trials.m: trial-average
    `[Time, Neuron, Trial]` via `tntr2tnc`, permute to TCN, then run
    `analyze_state_space`. Real MATLAB's trailing per-timepoint `pdist`
    loop (`pd = pdist(...)`) overwrites `pd` every iteration and never
    stores it into an array or return value -- dead/inert code (along
    with the empty "% plot individual trial trajectories" comment above
    it), not replicated here.
    """
    rsp_tnc = tntr2tnc(rsp_tntr, gid)
    rsp_tcn = rsp_tnc.transpose(0, 2, 1)
    return analyze_state_space(rsp_tcn, **kwargs)


def analyze_state_space_orig(rsp_tcn: np.ndarray, **kwargs) -> StateSpaceResult:
    """Port of libss/analyze_state_space_orig.m.

    Confirmed via direct source read to be the literal predecessor of
    `analyze_state_space` -- both files define an internal function
    literally named `analzye_state_space` (matching real MATLAB's own
    typo), and `_orig`'s body (z-score, PCA, `plot3_TCN`) is a strict
    subset of what the current `analyze_state_space` computes: no RDM,
    no Mahalanobis/Euclidean baseline distance. Since the overlapping
    computations (normalization, PCA) are identical between the two --
    not just similar -- this delegates to `analyze_state_space` rather
    than re-deriving the same PCA a second time; the returned
    `StateSpaceResult`'s `ss_rsp`/`rspTCN`/`pca_*`/`ps_score_3d` fields
    exactly match what `_orig` itself would produce, and the extra fields
    (`rdm`, `mahal_dist`, etc.) are simply unused by any real `_orig`
    caller rather than being a behavior change.
    """
    return analyze_state_space(rsp_tcn, **kwargs)


@dataclass
class StateSpaceTNCResult:
    ss_rsp: np.ndarray  # [(nTime*nCond), nNeuron], normalized
    pairwise_dist: np.ndarray  # [nTime, nCond*(nCond-1)/2], from RAW (pre-normalization) data
    rdm: np.ndarray  # [nCond, nCond], from RAW (pre-normalization) data
    pca_coef: np.ndarray
    pca_score: np.ndarray
    pca_latent: np.ndarray
    pca_explained: np.ndarray
    pca_mu: np.ndarray
    ps_score_3d: np.ndarray  # [nTime, nCond, nComponents]
    fig_pop: object = None  # 'Population responses' figure (plot=True)
    ax_traj: object = None  # 'Trajectories in the low-D space' axes (plot=True)


def analyze_state_space_tnc(
    rsp_tnc: np.ndarray, *, norm_method: str = "zscore", dist_method: str = "euclidean",
    plot: bool = False, cond_label=None, traj_cmap=None, i_cond=None, sampling_rate: float = 100.0,
    dim_method: str = "pca", neuron_label=None, animation=0,
) -> StateSpaceTNCResult:
    """Port of libss/analyze_state_space_TNC.m: the `[Time, Neuron, Cond]`
    -axis-order sibling of `analyze_state_space` (which takes
    `[Time, Cond, Neuron]`).

    **Correction**: an earlier version of this function delegated
    entirely to `analyze_state_space` (permuting TNC->TCN first), on the
    assumption that the two real MATLAB functions compute
    pairwise-distance/RDM/PCA identically, just on differently-ordered
    input. Real-MATLAB comparison against live `Y:\\NeuRLab\\Analysis\\`
    Motion Parallax data (`libss/demo_analyse_state_space.m`'s own
    workflow, run via the MATLAB MCP tool) proved that assumption
    **wrong** for `rdm`/`pairwise_dist` specifically: `analyze_state_space.m`
    (the current, better version) computes both from the *z-scored*
    `rsp_tcn` (it reassigns `rsp_tcn = ss2TCN(ss_rsp, ...)` right after
    normalizing), but `analyze_state_space_TNC.m`'s own body computes
    both from the **raw, un-normalized** `rspTNC` parameter directly --
    confirmed by reading its source line-by-line (`tmp = rspTNC(:, :, iC)`
    inside the RDM loop, `squeeze(rspTNC(iTime, :, :))'` inside the
    pairwise-distance loop -- neither ever references the z-scored
    `ss_rsp`). The wrapper's `pca_explained` happened to match exactly
    (PCA *is* computed from z-scored `ss_rsp` in both functions), which
    is what let the `rdm` mismatch slip through an initial sanity check
    that only compared PCA output -- a reminder to check every field a
    fixture provides, not just the first one that looks right. Now a
    real, standalone port matching `_TNC`'s actual body: PCA on the
    z-scored `ss_rsp`, `pairwise_dist`/`rdm` on the raw `rsp_tnc`.

    Real MATLAB's own `[res ss_rsp rspTCN] = ...` signature never
    actually assigns its 2nd/3rd declared outputs (`ss_rsp`/`rspTCN`) --
    only requestable because its one real caller
    (`demo_analyse_state_space.m`) only ever asks for the first output
    (`res`). This returns the `res`-struct-equivalent fields only
    (`ss_rsp` included for convenience, matching what MATLAB computes
    internally even though it's not part of `res` itself) -- no
    `eucl_dist`/`mahal_dist`/`eucl_dist_trial` fields, since `_TNC`'s body
    never computes them at all (unlike `analyze_state_space`, don't reuse
    `StateSpaceResult` here or those fields would silently read as
    fabricated zeros/NaN instead of "doesn't exist in real MATLAB").
    """
    # plot=True draws MATLAB's two figures (plotting.plot_state_space_tnc_population
    # and the plot3_tcn trajectory), returned as fig_pop/ax_traj. cond_label is
    # MATLAB's grp_label for this function; neuron_label/animation are declared
    # but never read in analyze_state_space_TNC.m.
    if dim_method != "pca":
        raise NotImplementedError(f"dim_method={dim_method!r}: only 'pca' exists in analyze_state_space_TNC.m")
    rsp_tnc = np.asarray(rsp_tnc, dtype=float)
    n_time, n_neuron, n_cond = rsp_tnc.shape

    ss_rsp = tnc2ss(rsp_tnc)
    if norm_method == "zscore":
        ss_rsp = (ss_rsp - ss_rsp.mean(axis=0)) / ss_rsp.std(axis=0, ddof=1)
    elif norm_method != "none":
        raise ValueError(f"Unknown norm_method: {norm_method}")

    # pairwise distance between conditions at each timepoint, from the RAW input
    pairwise_dist = np.array([pdist(rsp_tnc[i_t, :, :].T, metric=dist_method) for i_t in range(n_time)])

    # RDM (1 - Pearson correlation) between conditions, from the RAW input --
    # MATLAB's tmp(:) is a column-major (Fortran-order) flatten.
    mtx = np.stack([rsp_tnc[:, :, i_c].flatten(order="F") for i_c in range(n_cond)], axis=1)
    rho = np.corrcoef(mtx, rowvar=False)
    rdm = np.atleast_2d(1 - rho)  # MATLAB corr gives 1x1 for one condition

    n_components = min(ss_rsp.shape)
    pca = PCA(n_components=n_components)
    pca_score = pca.fit_transform(ss_rsp)
    pca_coef = pca.components_.T
    pca_latent = pca.explained_variance_
    pca_explained = pca.explained_variance_ratio_ * 100
    pca_mu = pca.mean_

    n_pc = pca_score.shape[1]
    ps_score_3d = pca_score.reshape(n_time, n_cond, n_pc, order="F")

    res = StateSpaceTNCResult(
        ss_rsp=ss_rsp,
        pairwise_dist=pairwise_dist,
        rdm=rdm,
        pca_coef=pca_coef,
        pca_score=pca_score,
        pca_latent=pca_latent,
        pca_explained=pca_explained,
        pca_mu=pca_mu,
        ps_score_3d=ps_score_3d,
    )
    if plot:
        from .plotting import plot3_tcn, plot_state_space_tnc_population

        res.fig_pop = plot_state_space_tnc_population(res, sampling_rate=sampling_rate, norm_method=norm_method)
        ic = np.arange(n_cond) if i_cond is None else np.asarray(i_cond)
        labels = [f"G{i + 1}" for i in range(n_cond)] if cond_label is None else list(cond_label)
        # MATLAB passes no tick_Time here, so plot3_TCN uses its own (1:nTime)/100 default
        res.ax_traj = plot3_tcn(
            ps_score_3d[:, ic, :3], grp_label=[labels[i] for i in ic],
            traj_cmap=None if traj_cmap is None else np.asarray(traj_cmap)[ic], view_info=2,
        )
    return res


@dataclass
class ClusterPsthsResult:
    pop_data: np.ndarray  # [nNeuron, nTime], post NaN-cropping/exclusion
    pop_data_x: np.ndarray  # [nTime]
    pc_score: np.ndarray
    pc_coef: np.ndarray
    sm_pc_coef: np.ndarray  # smoothed first ndim_coef_disp PC coefficients
    cid_kmeans: np.ndarray  # [nNeuron], 1-based cluster id
    fig_dimred: object = None  # "Dim. reduction using pca, nDim=N" figure
    fig_kmeans: object = None  # "k-means clustering based on PC scores, nclust=N" figure


def cluster_psths(
    comb_psth, *, nclust: int = 3, ndim: int = 10, dimred: str = "pca",
    auto_crop_x: bool = True, preproc: str = "none",
    ndim_coef_disp: int = 5, ndim_coef_disp_smooth_win: int = 5,
    random_state: int = 0, ax=None, test_diff=0,
) -> ClusterPsthsResult:
    """Port of libtimeseries/cluster_psths.m, scoped to what its one real
    caller (`demo_analyse_state_space.m`, via `plot_neuron_psths`) actually
    exercises: `dimred='pca'`, `cluster_methods='kmeans'` (the default --
    the function `return`s right after the kmeans section in real MATLAB
    when this is set, so the hierarchical-tree/t-SNE tail below it is
    genuinely dead code for every real call found), `test_diff=0`.

    Not ported: `dimred='nnmf'/'sparse_nnmf'` (raises `NotImplementedError`),
    the significance-testing branch (`test_diff` truthy --
    `clusterPairSigTest`/`disp_multiple_comparison_results`, needs the
    Parallel Computing Toolbox in real MATLAB and isn't exercised by the
    one real call found), the hierarchical-cluster-tree/t-SNE tail
    (`cluster_methods != 'kmeans'`, confirmed dead in practice per above),
    `border`/`border2`/`x_refs`/`image_cmap`/`cl`/`separate_psth_plot`
    (cosmetic reference-line/colormap/clipping options, unexercised).

    `comb_psth` may be a plain `[nNeuron, nTime]` array (real MATLAB's
    `'double'` branch -- e.g. `avg_psths.rate_rsp` pulled out of a `Psth`
    beforehand, matching `demo_analyse_state_space.m`'s own call) or a
    `Psth`-like object with `.rate_rsp`/`.x`/`.grpid` attributes (real
    MATLAB's `'struct'` branch, matching `plot_neuron_psths.m`'s own
    internal call). `kmeans`'s cluster seeding uses scikit-learn's
    `init='k-means++'` as the intended-behavior equivalent of real
    MATLAB's `kmeansinit` (a similar spread-seed heuristic, not a literal
    port of that specific algorithm -- clustering results are inherently
    seed/implementation-sensitive and nothing downstream depends on an
    exact cluster-id match).

    Validated against a live MATLAB run of real MATLAB's own
    `cluster_psths(avg_psths.rate_rsp, 'test_diff', 0)` call
    (`demo_analyse_state_space.m`'s final cell, `probe_recording_sample.mat`,
    10 real units) after the user fixed a real, pre-existing bug that
    used to crash the caller before reaching this function (see
    `plot_neuron_psths`'s docstring) -- PCA/reconstruction outputs
    matched visually and numerically, and `cid_kmeans`'s *grouping*
    (which units land in the same cluster) matched real MATLAB's
    `[1 3 1 1 3 3 1 1 2 3]` exactly, modulo arbitrary cluster-label
    numbering (expected, given the `kmeansinit`-vs-`k-means++` seeding
    difference noted above -- the grouping matching exactly despite that
    is what matters). See `tests/test_statespace_libss.py`'s
    `test_cluster_psths_matches_matlab_clustering`. Not independently
    re-checked: the excluded branches (`test_diff`, hierarchical-tree/
    t-SNE, `nnmf`) -- the one real call never exercises them.
    """
    import matplotlib.pyplot as plt

    from .colors import get_cmap, get_parula_cmap

    if test_diff:
        raise NotImplementedError(
            "cluster_psths: test_diff significance testing not ported (needs the Parallel Computing "
            "Toolbox in real MATLAB, unexercised by the one real caller found) -- pass test_diff=0"
        )

    if hasattr(comb_psth, "rate_rsp"):
        pop_data = np.asarray(comb_psth.rate_rsp, dtype=float)
        pop_data_x = np.asarray(comb_psth.x, dtype=float)
        b_v_grp = ~np.isnan(np.asarray(comb_psth.grpid, dtype=float))
    else:
        pop_data = np.asarray(comb_psth, dtype=float)
        pop_data_x = np.arange(1, pop_data.shape[1] + 1, dtype=float)
        b_v_grp = np.ones(pop_data.shape[0], dtype=bool)

    n_neuron = pop_data.shape[0]
    ndim = min(ndim, n_neuron)

    if auto_crop_x:
        b_vx = ~np.any(np.isnan(pop_data), axis=0)
        pop_data = pop_data[:, b_vx]
        pop_data_x = pop_data_x[b_vx]
        print(f"remove {(~b_vx).sum()} data points that contain NaNs => {b_vx.sum()} valid data points")

    b_v = b_v_grp & ~np.any(np.isnan(pop_data), axis=1)
    print(f"exclude {(~b_v).sum()}/{b_v.size} neurons whose grp or data contain NaN")
    pop_data = pop_data[b_v, :]

    if preproc == "zscore":
        # MATLAB's bare zscore(X) normalizes each COLUMN (dim 1) independently.
        pop_data = (pop_data - pop_data.mean(axis=0)) / pop_data.std(axis=0, ddof=1)
    elif preproc != "none":
        raise ValueError(f"Unknown norm method: {preproc}")

    ndim = min(ndim, pop_data.shape[0])

    if dimred not in ("pca", "PCA"):
        raise NotImplementedError(f"dimred={dimred!r} not ported -- only 'pca' (nnmf/sparse_nnmf unexercised by the one real caller found)")

    n_components = min(ndim, min(pop_data.shape))
    pca = PCA(n_components=n_components)
    pc_score = pca.fit_transform(pop_data)
    pc_coef = pca.components_.T
    pc_explained = pca.explained_variance_ratio_ * 100
    tot_explained = np.cumsum(pc_explained)

    n_disp = min(ndim_coef_disp, pc_coef.shape[1])
    if ndim_coef_disp_smooth_win and ndim_coef_disp_smooth_win > 0:
        kernel = np.ones(ndim_coef_disp_smooth_win) / ndim_coef_disp_smooth_win
        sm_pc_coef = np.column_stack([np.convolve(pc_coef[:, i], kernel, mode="same") for i in range(n_disp)])
    else:
        sm_pc_coef = pc_coef[:, :n_disp]

    nclust_eff = min(nclust, pop_data.shape[0])
    km = KMeans(n_clusters=nclust_eff, init="k-means++", n_init=10, random_state=random_state)
    cid_kmeans = km.fit_predict(pc_score) + 1  # 1-based, matching MATLAB

    # --- figure 1: "Dim. reduction using pca, nDim = N" (real MATLAB's
    # setpanel(2,2,...) figure). Real MATLAB's `p.gna` ("get next panel")
    # fills panels COLUMN-MAJOR (top-to-bottom within a column, then the
    # next column) -- same convention as MATLAB's own `(:)` flattening
    # elsewhere in this project -- not row-major. Call order in the real
    # source is heatmap, PC-lines, reconstructed, variance-explained, but
    # that lands as heatmap=(1,1) top-left, PC-lines=(2,1) BOTTOM-left,
    # reconstructed=(1,2) TOP-right, variance=(2,2) bottom-right --
    # confirmed against the real exported figure (an earlier draft
    # assumed row-major and put PC-lines top-right/reconstructed
    # bottom-left, swapped). ------------------------------------------------
    fig1, ax_grid = plt.subplots(2, 2, figsize=(9, 8))
    (ax_pop, ax_recon), (ax_pc, ax_var) = ax_grid

    im0 = ax_pop.imshow(pop_data, aspect="auto", cmap=get_parula_cmap())
    ax_pop.set_ylabel("Obs. #")
    ax_pop.set_xlabel("Variables or Time")
    ax_pop.set_title(f"{pop_data.shape[0]} obs * {pop_data.shape[1]} variables data")
    fig1.colorbar(im0, ax=ax_pop)

    ax_pc.plot(sm_pc_coef)
    ax_pc.legend([f"PC{i + 1}" for i in range(n_disp)], fontsize=8)
    ax_pc.set_title(f"PCs, nDim = {ndim}")

    est_pop_data = pc_score[:, : min(pc_score.shape[1], ndim)] @ pc_coef[:, : min(pc_coef.shape[1], ndim)].T
    im2 = ax_recon.imshow(est_pop_data, aspect="auto", cmap=get_parula_cmap())
    ax_recon.set_title(f"Reconstructed data using nDim = {ndim}")
    fig1.colorbar(im2, ax=ax_recon)

    ax_var.plot(pc_explained[:10], "-o", ms=3, label="Ind")
    ax_var.plot(tot_explained[:10], "-o", ms=3, label="Accum")
    ax_var.set_ylim(0, 100)
    ax_var.set_xlabel("PC")
    ax_var.set_ylabel("% variance")
    ax_var.legend()
    ax_var.set_title("% variance explained")

    fig1.suptitle(f"Dim. reduction using {dimred}, nDim = {ndim}")
    fig1.tight_layout()

    # --- figure 2: "k-means clustering based on PC scores, nclust = N"
    # (real MATLAB's p1.pack('h', {1/4 1/4 1/2}) 3-column layout: col 1 =
    # 2D/3D PC-score projections, col 2 = sorted-by-cluster raster +
    # cluster-size bar, col 3 (real MATLAB's plot_timecourse-via-
    # use_this_psth raster+average-line pair -- reproduced here directly
    # via compute_avggrp/plot_psma on the same sorted data instead of
    # going through the still-unported use_this_psth reuse path, since
    # the effect is identical: a per-cluster mean+SEM trace) -------------
    cmap = get_cmap(int(cid_kmeans.max()))
    point_colors = cmap[cid_kmeans - 1]
    i_s = np.argsort(cid_kmeans, kind="stable")

    from .plot_timecourse import image_continuous_array

    fig2 = plt.figure(figsize=(15, 8))
    outer = fig2.add_gridspec(1, 3, width_ratios=[1, 1, 2])
    # extra hspace in col1 -- the 3D projection's own title/tick labels
    # otherwise collide with the 2D scatter above it (matplotlib's 3D
    # axes don't reserve layout space the way 2D axes do).
    col1 = outer[0].subgridspec(2, 1, height_ratios=[1, 1], hspace=0.35)
    col2 = outer[1].subgridspec(2, 1, height_ratios=[1, 1])
    col3 = outer[2].subgridspec(2, 1, height_ratios=[0.7, 0.3])

    ax_2d = fig2.add_subplot(col1[0])
    ax_2d.scatter(pc_score[:, 0], pc_score[:, 1], c=point_colors, s=30)
    ax_2d.set_title("Projection on a 2D plane")
    ax_2d.set_xlabel("PC1")
    ax_2d.set_ylabel("PC2")

    ax_3d = fig2.add_subplot(col1[1], projection="3d")
    if pc_score.shape[1] >= 3:
        ax_3d.scatter(pc_score[:, 0], pc_score[:, 1], pc_score[:, 2], c=point_colors, s=30)
    ax_3d.set_title("Projection on a 3D space")
    ax_3d.set_xlabel("PC1")
    ax_3d.set_ylabel("PC2")
    ax_3d.set_zlabel("PC3")

    ax_sorted = fig2.add_subplot(col2[0])
    image_continuous_array(pop_data_x, pop_data[i_s, :], cid_kmeans[i_s], ax=ax_sorted, cmap=cmap, adjust_clim=1.0)
    ax_sorted.set_title("Sorted by cluster")

    ax_freq = fig2.add_subplot(col2[1])
    cluster_sizes = np.array([(cid_kmeans == c).sum() for c in range(1, nclust_eff + 1)])
    ax_freq.bar(np.arange(1, nclust_eff + 1), cluster_sizes)
    ax_freq.set_xlabel("Cluster ID")
    ax_freq.set_ylabel("Frequency")

    ax_raster2 = fig2.add_subplot(col3[0])
    image_continuous_array(pop_data_x, pop_data[i_s, :], cid_kmeans[i_s], ax=ax_raster2, cmap=cmap, adjust_clim=1.0, show_colorbar=False)
    ax_raster2.set_title(f"N={pop_data.shape[0]}/{pop_data.shape[0]}(-0)")

    ax_avg = fig2.add_subplot(col3[1])
    from .avggrp import compute_avggrp
    from .plot_timecourse import plot_psma

    cluster_psth = compute_avggrp(pop_data_x, pop_data[i_s, :], cid_kmeans[i_s].astype(float))
    plot_psma(cluster_psth, cmap=cmap, ax=ax_avg, show_legend=True)

    fig2.suptitle(f"k-means clustering based on PC scores, nclust = {nclust_eff}")

    return ClusterPsthsResult(
        pop_data=pop_data, pop_data_x=pop_data_x, pc_score=pc_score, pc_coef=pc_coef,
        sm_pc_coef=sm_pc_coef, cid_kmeans=cid_kmeans, fig_dimred=fig1, fig_kmeans=fig2,
    )
