# analyze_state_space expects rsp_tcn as [Time, Cond, Neuron] (swapped from
# PsthMD.mean's [Time, Neuron, Group] -- see CLAUDE.md). Also see CLAUDE.md's
# "Testing / MATLAB parity" section for the zscore ddof=1 / fitgmdist ddof=0
# precision gotchas before touching the normalization or Mahalanobis code.
from dataclasses import dataclass

import numpy as np
from scipy.spatial.distance import pdist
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
    """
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
    rdm = 1 - rho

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

    return StateSpaceResult(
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
