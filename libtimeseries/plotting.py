# Axis order and grpid conventions (esp. the Neuron/Group swap between
# psth.mean and analyze_state_space's rsp_tcn) are documented in CLAUDE.md
# -- read it before changing shapes/indexing here.
import numpy as np


def plot3_tcn(pc_score, *, tick_time=None, grp_label=None, traj_cmap=None, view_info=None, ax=None):
    """Port of the static (non-animated/non-UI) part of libss/plot3_TCN.m.

    pc_score : array [nTime, nCond, nDim>=3] (only the first 3 dims are used)
    view_info : None, 2 (MATLAB's `view(2)` top-down shorthand), or an
        (elev, azim) tuple passed to Axes3D.view_init
    """
    import matplotlib.pyplot as plt

    n_time, n_cond, n_dim = pc_score.shape
    if n_dim > 3:
        pc_score = pc_score[:, :, :3]

    if tick_time is None:
        tick_time = np.arange(1, n_time + 1) / 100.0
    tick_time = np.asarray(tick_time, dtype=float)

    if traj_cmap is None:
        traj_cmap = plt.get_cmap("cool")(np.linspace(0, 1, n_cond))
    traj_cmap = np.asarray(traj_cmap)

    if grp_label is None:
        grp_label = [f"G{i + 1}" for i in range(n_cond)]

    if ax is None:
        fig = plt.figure()
        ax = fig.add_subplot(projection="3d")

    i_zero = int(np.argmin(np.abs(tick_time)))

    for i_c in range(n_cond):
        color = traj_cmap[i_c]
        traj = pc_score[:, i_c, :]
        ax.plot(traj[:, 0], traj[:, 1], traj[:, 2], color=color, label=grp_label[i_c])
        ax.scatter(*traj[0], color="k", marker="o")  # start
        ax.scatter(*traj[i_zero], color="k", marker="+")  # t=0
        ax.scatter(*traj[-1], color="k", marker="x")  # end

    ax.set_xlabel("Dim1")
    ax.set_ylabel("Dim2")
    ax.set_zlabel("Dim3")
    ax.legend(loc="center left", bbox_to_anchor=(1.0, 0.5))
    ax.set_title(f"{tick_time[0]:.1f}s / [{tick_time[0]:.1f}s {tick_time[-1]:.1f}s]")

    if view_info == 2:
        ax.view_init(elev=90, azim=-90)
    elif view_info is not None:
        ax.view_init(*view_info)

    return ax


def plot_psma_md(psth, i_neuron: int, *, ax=None, cmap=None, valid_x_crit: float = 0.5):
    """Per-neuron mean +/- SEM group plot, analogous to plot_psma.m sliced
    at a single neuron (the 'mavgMD' branch of plot_timecourseMD.m)."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots()

    cmap = psth.cmap if cmap is None else cmap
    x = psth.x
    for rank, i_g in enumerate(psth.idx_sorted_by_num):
        mean_g = psth.mean[:, i_neuron, i_g - 1]
        sem_g = psth.sem[:, i_neuron, i_g - 1]
        numel_g = psth.numel[:, i_neuron, i_g - 1]
        n_g = psth.n_grp[i_g - 1]
        is_valid = ~np.isnan(mean_g) & ~np.isnan(sem_g) & (numel_g > n_g * valid_x_crit)
        if not np.any(is_valid):
            continue
        color = cmap[i_g - 1]
        ax.plot(x[is_valid], mean_g[is_valid], color=color, label=str(psth.gname[i_g - 1]))
        ax.fill_between(
            x[is_valid],
            mean_g[is_valid] - sem_g[is_valid],
            mean_g[is_valid] + sem_g[is_valid],
            color=color,
            alpha=0.3,
            linewidth=0,
        )
    ax.axvline(0, color="k", linestyle=":", linewidth=0.5)
    ax.axhline(0, color="k", linestyle=":", linewidth=0.5)
    ax.set_xlabel("Time (s)")
    if psth.n_color > 1:
        ax.legend(fontsize=7)
    return ax


def plot_mxmygrp_tr(x, y, grp, *, cmap=None, mcolor=None, ssize=10, ax=None, downsample_n=10, line_style="-"):
    """Port of libpopulation/plot_mxmygrp_tr.m: per-trial 2D trajectory
    (x(t) vs y(t)), colored by group.

    x, y : array [nTime, nTrial]
    grp : array [nTrial], 1-based group id (NaN for excluded trials)
    mcolor : optional array [nTime, nTrial] used to color a downsampled
        scatter overlay (e.g. a covarying photometry signal)
    """
    import matplotlib.pyplot as plt

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    grp = np.asarray(grp, dtype=float).ravel()
    if x.shape != y.shape:
        raise ValueError("x and y must have the same shape")
    if grp.size != x.shape[1]:
        raise ValueError("grp size must match the number of trials (columns of x/y)")

    unique_grp = np.unique(grp[~np.isnan(grp)])
    n_grp = unique_grp.size
    if cmap is None:
        cmap = plt.get_cmap("jet")(np.linspace(0, 1, n_grp))
    cmap = np.asarray(cmap)
    if cmap.shape[0] != n_grp:
        raise ValueError(f"cmap rows ({cmap.shape[0]}) must match # of groups ({n_grp})")

    if ax is None:
        _, ax = plt.subplots()

    handles = {}
    for i_g, g_val in enumerate(unique_grp):
        cols = np.where(grp == g_val)[0]
        if cols.size == 0:
            continue
        lines = ax.plot(x[:, cols], y[:, cols], line_style, color=cmap[i_g])
        handles[g_val] = lines[0]

    if mcolor is not None:
        mcolor = np.asarray(mcolor, dtype=float)
        xs = x.ravel(order="F")[::downsample_n]
        ys = y.ravel(order="F")[::downsample_n]
        cs = mcolor.ravel(order="F")[::downsample_n]
        ax.scatter(xs, ys, s=ssize, c=cs)

    ax.legend(list(handles.values()), [str(g) for g in handles], fontsize=7)
    return ax, handles


def plot_two_neuron_trajectory(
    psth,
    ts_resp,
    trigger,
    trial_start,
    trial_end,
    *,
    sampling_rate: float = 1000.0,
    scolor=None,
    ssize: int = 10,
    ax=None,
):
    """Port of the nNeuron==2 branch of plot_timecourseMD.m: per-trial
    trajectory in the raw 2-neuron response space (array_rsp, not the
    trial-averaged/normalized state-space path used for nNeuron>2), with
    trigger/start/end markers in the raw ts_resp space.

    psth : PsthMD with psth.array_rsp of shape [nTime, 2, nTrial] set
        (plot_timecourse_md sets this after compute_avggrp_tnc)
    ts_resp : array [nTime, 2], the raw stream passed to compute_rate_md
    trigger, trial_start, trial_end : same ms-based arguments passed to
        compute_rate_md
    """
    import matplotlib.pyplot as plt

    array_rsp = psth.array_rsp
    if array_rsp is None or array_rsp.shape[1] != 2:
        raise ValueError("plot_two_neuron_trajectory requires psth.array_rsp with exactly 2 neurons")

    grpid = psth.grpid
    n_trial = grpid.size
    # sort trials by group (NaN last), then by trial index -- mirrors
    # MATLAB's [~, idx_trials] = sortrows([grp (1:n_trial)'])
    sort_key = np.where(np.isnan(grpid), np.inf, grpid)
    idx_trials = np.lexsort((np.arange(n_trial), sort_key))

    x_traj = array_rsp[:, 0, idx_trials]
    y_traj = array_rsp[:, 1, idx_trials]
    grp_sorted = grpid[idx_trials]

    mcolor = None
    if scolor is not None:
        from .align import train2array_varwinmd

        t_event = np.round(np.asarray(trigger, dtype=float) / 1000.0 * sampling_rate)
        t_on = np.round(np.asarray(trial_start, dtype=float) / 1000.0 * sampling_rate)
        t_off = np.round(np.asarray(trial_end, dtype=float) / 1000.0 * sampling_rate)
        array_scolor, _ = train2array_varwinmd(scolor, t_event, t_on, t_off, dim_type="TNE")
        mcolor = array_scolor[:, 0, idx_trials]

    if ax is None:
        _, ax = plt.subplots()

    plot_mxmygrp_tr(x_traj, y_traj, grp_sorted, cmap=psth.cmap, mcolor=mcolor, ssize=ssize, ax=ax)

    ts_resp = np.asarray(ts_resp, dtype=float)
    n_time_stream = ts_resp.shape[0]
    trigger = np.asarray(trigger, dtype=float).ravel()
    trial_start_arr = np.asarray(trial_start, dtype=float).ravel()
    trial_end_arr = np.asarray(trial_end, dtype=float).ravel()
    t_start_abs = trigger + trial_start_arr if trial_start_arr.size == 1 else trial_start_arr
    t_end_abs = trigger + trial_end_arr if trial_end_arr.size == 1 else trial_end_arr

    def mark(t_ms, marker):
        idx = np.round(t_ms / 1000.0 * sampling_rate).astype(int) - 1  # 0-based sample index
        for i_g in range(1, psth.n_color + 1):
            mask = (grpid == i_g) & (idx >= 0) & (idx < n_time_stream)
            if not np.any(mask):
                continue
            pts = ts_resp[idx[mask]]
            ax.scatter(pts[:, 0], pts[:, 1], color=psth.cmap[i_g - 1], marker=marker)

    mark(trigger, "+")
    mark(t_start_abs, "o")
    mark(t_end_abs, "x")

    n_valid = int(np.sum(~np.isnan(grpid)))
    ax.set_title(f"N={n_valid}/{n_trial}(-{n_trial - n_valid})")
    ax.set_aspect("equal", adjustable="box")
    return ax


def plot_raster_image(x, data_trial_x_time, *, ax=None, cmap="viridis", **imshow_kwargs):
    """Single-channel [nTrial x nTime] response image, analogous to
    image_continuous_array.m as used for the nNeuron==1 branch of
    plot_timecourseMD.m."""
    import matplotlib.pyplot as plt

    if ax is None:
        _, ax = plt.subplots()
    extent = [x[0], x[-1], data_trial_x_time.shape[0], 0]
    ax.imshow(data_trial_x_time, aspect="auto", extent=extent, cmap=cmap, **imshow_kwargs)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Trial")
    return ax
