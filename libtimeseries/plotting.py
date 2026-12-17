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


def animate_plot3_tcn(
    pc_score, *, tick_time=None, grp_label=None, traj_cmap=None, view_info=None, ax=None,
    frame_step: int | None = None, interval_ms: float = 10,
):
    """Animated version of `plot3_tcn` -- port of libss/plot3_TCN.m's
    `travel_3D` per-frame update logic (move the `hTraveler3` marker along
    the trajectory, updating the title with elapsed time). This is the
    non-interactive, auto-play-once form; see `animate_plot3_tcn_interactive`
    for the button-driven (Travel/Pause/Resume) version.

    `save_output`'s `VideoWriter`-based MP4 export is covered directly by
    calling `.save('out.mp4')`/`.save('out.gif')` on the returned
    `FuncAnimation` -- matplotlib's own equivalent of that frame-capture
    loop (MP4 export needs an `ffmpeg` binary on the `PATH`, or install
    the optional `imageio-ffmpeg` extra and set
    `plt.rcParams['animation.ffmpeg_path'] = imageio_ffmpeg.get_ffmpeg_exe()`
    once at startup -- confirmed working end-to-end this way; GIF export
    via the `pillow` writer needs no extra setup).

    `frame_step` defaults to `round(nTime/500)` (minimum 1), matching real
    MATLAB's own `inc = round(nTime/500); if inc<1, inc=1;`.

    Draws the static trajectory first (via `plot3_tcn`) so the moving
    marker has a path to travel along; returns the `FuncAnimation`
    instance (the caller is responsible for keeping a reference to it --
    matplotlib garbage-collects and silently stops unreferenced
    animations, same footgun `FuncAnimation` always has).
    """
    import matplotlib.animation as mpl_animation

    ax = plot3_tcn(pc_score, tick_time=tick_time, grp_label=grp_label, traj_cmap=traj_cmap, view_info=view_info, ax=ax)
    fig = ax.figure

    n_time = pc_score.shape[0]
    if tick_time is None:
        tick_time = np.arange(1, n_time + 1) / 100.0
    tick_time = np.asarray(tick_time, dtype=float)

    if frame_step is None:
        frame_step = max(1, round(n_time / 500))
    frames = list(range(0, n_time, frame_step))

    (traveler,) = ax.plot(pc_score[0, :, 0], pc_score[0, :, 1], pc_score[0, :, 2], "kv")

    def update(i_time):
        traveler.set_data_3d(pc_score[i_time, :, 0], pc_score[i_time, :, 1], pc_score[i_time, :, 2])
        ax.set_title(f"{tick_time[i_time]:.1f}s / [{tick_time[0]:.1f}s {tick_time[-1]:.1f}s]")
        return (traveler,)

    return mpl_animation.FuncAnimation(fig, update, frames=frames, interval=interval_ms, blit=False)


def animate_plot3_tcn_interactive(
    pc_score, *, tick_time=None, grp_label=None, traj_cmap=None, view_info=None, ax=None,
    frame_step: int | None = None, interval_ms: float = 100,
):
    """Interactive, button-driven version of `animate_plot3_tcn` -- port
    of libss/plot3_TCN.m's Travel/Pause/Resume `uicontrol` buttons.

    Real MATLAB's Pause/Resume mechanism (`pause_travel_3D`/
    `resume_travel_3D`, bare `uiwait`/`uiresume`) relies on MATLAB's
    synchronous callback dispatch re-entering the event queue during
    `travel_3D`'s own `drawnow`/`pause(0.1)` calls -- clicking Pause mid-
    travel recurses into a nested callback that blocks on `uiwait` until
    Resume's callback calls `uiresume`, which unwinds back into the
    suspended `travel_3D` loop. There's no equivalent to translate
    literally (Python has no reentrant-callback-during-a-blocking-call
    primitive matplotlib hooks into); this reproduces the same
    user-facing behavior instead via matplotlib's own idiomatic
    play/pause primitive, a `figure.canvas.new_timer` started and stopped
    from the button callbacks -- consistent with this project's standing
    "implement the intended behavior, not an unportable implementation
    detail" practice (see CLAUDE.md's "Known deviations").

    Button semantics match real MATLAB exactly:
    - **Travel**: (re)starts playback from the first frame, even if a
      previous playback was mid-way or paused -- matches real MATLAB's
      `travel_3D` always looping `for iTime = 1:inc:nTime` from the top.
    - **Pause**: halts playback at the current frame.
    - **Resume**: continues playback from wherever it was paused (does
      NOT restart) -- matches real MATLAB's `uiresume` continuing
      `travel_3D`'s loop from its currently-suspended iteration.

    `save_output`'s `VideoWriter` MP4-export button is not ported --
    unlike Travel/Pause/Resume, that one already has a strictly better
    non-GUI equivalent (`animate_plot3_tcn(...).save('out.mp4')`, see its
    docstring), so adding a redundant button for it isn't worth the
    complexity.

    Requires an interactive matplotlib backend (e.g. `%matplotlib widget`
    in Jupyter, or a local Qt/Tk backend) to actually see the buttons
    respond -- under the non-interactive `Agg` backend this project's
    tests use, the buttons construct and are clickable via
    `Button.on_clicked` callbacks invoked directly, but nothing renders,
    same limitation real MATLAB's `uicontrol` buttons would have with no
    display attached. Returns `fig`; keeps the `Button`/timer objects
    alive as `fig._pylibkm_widgets` (matplotlib widgets are otherwise
    garbage-collected and silently stop responding once their last
    Python reference drops, same footgun as `FuncAnimation` itself).
    """
    import matplotlib.widgets as mpl_widgets

    ax = plot3_tcn(pc_score, tick_time=tick_time, grp_label=grp_label, traj_cmap=traj_cmap, view_info=view_info, ax=ax)
    fig = ax.figure
    fig.subplots_adjust(left=0.28)

    n_time = pc_score.shape[0]
    if tick_time is None:
        tick_time = np.arange(1, n_time + 1) / 100.0
    tick_time = np.asarray(tick_time, dtype=float)
    if frame_step is None:
        frame_step = max(1, round(n_time / 500))

    (traveler,) = ax.plot(pc_score[0, :, 0], pc_score[0, :, 1], pc_score[0, :, 2], "kv")

    state = {"i_time": 0}

    def _draw_frame(i_time):
        traveler.set_data_3d(pc_score[i_time, :, 0], pc_score[i_time, :, 1], pc_score[i_time, :, 2])
        ax.set_title(f"{tick_time[i_time]:.1f}s / [{tick_time[0]:.1f}s {tick_time[-1]:.1f}s]")
        fig.canvas.draw_idle()

    timer = fig.canvas.new_timer(interval=interval_ms)

    def _step():
        i_time = state["i_time"]
        if i_time >= n_time:
            timer.stop()
            return
        _draw_frame(i_time)
        state["i_time"] = i_time + frame_step

    timer.add_callback(_step)

    def on_travel(_event):
        timer.stop()
        state["i_time"] = 0
        timer.start()

    def on_pause(_event):
        timer.stop()

    def on_resume(_event):
        timer.start()

    ax_travel = fig.add_axes([0.02, 0.75, 0.18, 0.06])
    ax_pause = fig.add_axes([0.02, 0.67, 0.18, 0.06])
    ax_resume = fig.add_axes([0.02, 0.59, 0.18, 0.06])
    b_travel = mpl_widgets.Button(ax_travel, "Travel")
    b_pause = mpl_widgets.Button(ax_pause, "Pause")
    b_resume = mpl_widgets.Button(ax_resume, "Resume")
    b_travel.on_clicked(on_travel)
    b_pause.on_clicked(on_pause)
    b_resume.on_clicked(on_resume)

    fig._pylibkm_widgets = (b_travel, b_pause, b_resume, timer)

    return fig


def plot_tcn(pc_score, *, ax=None):
    """Port of the static (non-animated) part of libss/plot_TCN.m -- the
    2D predecessor of `plot3_tcn`. Real MATLAB's own doc comment says
    "Please use plot3_TCN instead. This will be deprecated." -- kept as
    its own function since a real caller may still invoke it under this
    name; only its `travel_3D`/animation callback is excluded, same
    exclusion precedent as `plot3_tcn`'s own animation/UI bits. Real
    MATLAB's `grp_label` option is accepted by `process_varargin` but
    never actually read by the function body (confirmed by direct source
    read) -- not implemented here either, faithfully.

    pc_score : array [nTime, nCond, nDim>=2] (only the first 2 dims are used)
    """
    import matplotlib.pyplot as plt

    n_time, n_cond, _n_dim = pc_score.shape

    if ax is None:
        _, ax = plt.subplots()

    for i_c in range(n_cond):
        traj = pc_score[:, i_c, :2]
        ax.plot(traj[:, 0], traj[:, 1])

    for i_c in range(n_cond):
        traj = pc_score[:, i_c, :2]
        ax.plot(traj[0, 0], traj[0, 1], "ko")  # start
        ax.plot(traj[-1, 0], traj[-1, 1], "kx")  # end

    ax.set_xlabel("PC1")
    ax.set_ylabel("PC2")

    return ax


def animate_plot_tcn(pc_score, *, ax=None, sampling_rate: float = 100.0, frame_step: int | None = None, interval_ms: float = 10):
    """Animated version of `plot_tcn` -- port of libss/plot_TCN.m's own
    `if animation ... end` frame loop. Unlike `plot3_TCN.m`'s
    button-triggered `travel_3D`, this loop in real MATLAB auto-plays
    unconditionally (no `uicontrol`/callback wiring at all) -- so there's
    no UI exclusion needed here, the whole loop translates directly.
    (`plot_TCN.m` does also define a `travel_3D` nested function, but it's
    dead/orphaned in that file -- nothing in `plot_TCN.m`'s own body ever
    sets up a `uicontrol` to call it, unlike `plot3_TCN.m` where the
    equivalent function IS wired to a real button; not replicated.)

    `frame_step` defaults to `round(nTime/500)` (minimum 1), matching real
    MATLAB's own `inc_time = round(nTime/500); if inc_time<1, inc_time=1;`.
    Returns a `matplotlib.animation.FuncAnimation` -- see
    `animate_plot3_tcn`'s docstring for the `.save(...)`-instead-of-a-
    button-callback rationale and the "keep a reference" gotcha.
    """
    import matplotlib.animation as mpl_animation

    ax = plot_tcn(pc_score, ax=ax)
    fig = ax.figure

    n_time = pc_score.shape[0]
    if frame_step is None:
        frame_step = max(1, round(n_time / 500))
    frames = list(range(0, n_time, frame_step))

    (traveler,) = ax.plot(pc_score[0, :, 0], pc_score[0, :, 1], "kv")

    def update(i_time):
        traveler.set_data(pc_score[i_time, :, 0], pc_score[i_time, :, 1])
        ax.set_title(f"{i_time / sampling_rate:.1f}s")
        return (traveler,)

    return mpl_animation.FuncAnimation(fig, update, frames=frames, interval=interval_ms, blit=False)


def animate_plot_tcn_interactive(
    pc_score, *, ax=None, sampling_rate: float = 100.0, frame_step: int | None = None, interval_ms: float = 100,
):
    """Interactive, button-driven version of `animate_plot_tcn`.

    Real `plot_TCN.m` itself has no button UI (its animation auto-plays
    unconditionally, see `animate_plot_tcn`'s docstring) -- these buttons
    are added here purely for API symmetry with `animate_plot3_tcn_interactive`,
    modeled on `plot3_TCN.m`'s real Travel/Pause/Resume buttons since the
    underlying frame-advance logic is otherwise identical between the 2D
    and 3D versions. See `animate_plot3_tcn_interactive`'s docstring for
    the full uiwait/uiresume-vs-matplotlib-timer rationale and the same
    "keep a reference"/interactive-backend caveats -- both apply here
    unchanged.
    """
    import matplotlib.widgets as mpl_widgets

    ax = plot_tcn(pc_score, ax=ax)
    fig = ax.figure
    fig.subplots_adjust(left=0.28)

    n_time = pc_score.shape[0]
    if frame_step is None:
        frame_step = max(1, round(n_time / 500))

    (traveler,) = ax.plot(pc_score[0, :, 0], pc_score[0, :, 1], "kv")

    state = {"i_time": 0}

    def _draw_frame(i_time):
        traveler.set_data(pc_score[i_time, :, 0], pc_score[i_time, :, 1])
        ax.set_title(f"{i_time / sampling_rate:.1f}s")
        fig.canvas.draw_idle()

    timer = fig.canvas.new_timer(interval=interval_ms)

    def _step():
        i_time = state["i_time"]
        if i_time >= n_time:
            timer.stop()
            return
        _draw_frame(i_time)
        state["i_time"] = i_time + frame_step

    timer.add_callback(_step)

    def on_travel(_event):
        timer.stop()
        state["i_time"] = 0
        timer.start()

    def on_pause(_event):
        timer.stop()

    def on_resume(_event):
        timer.start()

    ax_travel = fig.add_axes([0.02, 0.75, 0.18, 0.06])
    ax_pause = fig.add_axes([0.02, 0.67, 0.18, 0.06])
    ax_resume = fig.add_axes([0.02, 0.59, 0.18, 0.06])
    b_travel = mpl_widgets.Button(ax_travel, "Travel")
    b_pause = mpl_widgets.Button(ax_pause, "Pause")
    b_resume = mpl_widgets.Button(ax_resume, "Resume")
    b_travel.on_clicked(on_travel)
    b_pause.on_clicked(on_pause)
    b_resume.on_clicked(on_resume)

    fig._pylibkm_widgets = (b_travel, b_pause, b_resume, timer)

    return fig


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


def _refs_at_zero(ax, tick_time):
    # MATLAB: if tick_Time(1)*tick_Time(end) < 0, draw_refs(0, 0, NaN); xlim(...)
    from .plot_timecourse import draw_refs

    if tick_time[0] * tick_time[-1] < 0:
        ax.set_xlim(tick_time[0], tick_time[-1])
        draw_refs(0, 0, np.nan, ax=ax)


def plot_state_space_population(res, *, traj_cmap=None, norm_method: str = "zscore"):
    """The 'Population responses, norm. by <norm_method>' figure that
    libss/analyze_state_space.m draws (setfig(3,3), panels filled row by
    row): z-scored responses (top, two cells wide), pairwise distance,
    Euclidean and Mahalanobis distance from baseline, RDM, PCA variance
    explained and |coef| of the first 5 PCs. `res` is a StateSpaceResult.

    MATLAB colours the Euclidean-distance lines with `traj_cmap(iC,:)` and
    errors when no traj_cmap is given (the demo's first
    analyze_state_space call stops there). Here the default is the same
    `cool` map plot3_tcn uses for the trajectories.
    """
    import matplotlib.pyplot as plt

    from .colors import get_parula_cmap

    tick = np.asarray(res.tick_time, dtype=float)
    ss = res.ss_rsp
    n_time, n_cond, _ = res.rspTCN.shape
    if traj_cmap is None:
        traj_cmap = plt.get_cmap("cool")(np.linspace(0, 1, n_cond))
    traj_cmap = np.asarray(traj_cmap)
    parula = get_parula_cmap()

    fig = plt.figure(figsize=(13, 10))
    fig.suptitle(f"Population responses, norm. by {norm_method}")
    gs = fig.add_gridspec(3, 3)
    ax = fig.add_subplot(gs[0, :2])
    if n_cond == 1:
        im = ax.imshow(ss.T, aspect="auto", cmap=parula, origin="upper",
                       extent=[tick[0], tick[-1], ss.shape[1] + 0.5, 0.5])
        # MATLAB draws the t=0 line, then calls imagesc again on top of it,
        # so only the xlim change survives.
        if tick[0] * tick[-1] < 0:
            ax.set_xlim(tick[0], tick[-1])
        ax.set_xlabel("Time (s)")
    else:
        # concatenated conditions: x is the sample index, not time
        im = ax.imshow(ss.T, aspect="auto", cmap=parula, origin="upper",
                       extent=[0.5, ss.shape[0] + 0.5, ss.shape[1] + 0.5, 0.5])
        for x in np.arange(1, n_cond + 1) * n_time:
            ax.axvline(x, color="k", ls="-", lw=0.5)
        for x in np.flatnonzero(np.tile(tick, n_cond) == 0) + 1:
            ax.axvline(x, color="k", ls=":", lw=0.5)
    ax.set_ylabel("Neuron")
    fig.colorbar(im, ax=ax)
    ax.set_title(f"{ss.shape[0]} timepoints, {ss.shape[1]} neurons", fontsize=9)

    ax = fig.add_subplot(gs[0, 2])
    if res.pairwise_dist.size:
        ax.plot(tick, res.pairwise_dist)
    _refs_at_zero(ax, tick)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Distance")
    ax.set_title(f"Pairwise distance ({res.pairwise_dist.shape[1]} pairs)", fontsize=9)

    ax = fig.add_subplot(gs[1, 0])
    if res.eucl_dist_trial is not None:
        ax.plot(tick, res.eucl_dist_trial, color=[0.5, 0.5, 0.5])
        ax.plot(tick, np.nanmean(res.eucl_dist_trial, axis=1), color="r")
    for i_c in range(n_cond):
        ax.plot(tick, res.eucl_dist[:, i_c], color=traj_cmap[i_c], lw=3, label=res.grp_label[i_c])
    _refs_at_zero(ax, tick)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Distance")
    ax.set_title("Euclidean dist.")
    ax.legend(fontsize=6)

    ax = fig.add_subplot(gs[1, 1])
    ax.plot(tick, res.mahal_dist)
    _refs_at_zero(ax, tick)
    ax.set_xlabel("Time (s)")
    ax.set_ylabel("Distance")
    ax.set_title("Mahalanobis dist.")

    ax = fig.add_subplot(gs[1, 2])
    fig.colorbar(ax.imshow(res.rdm, cmap=parula, extent=[0.5, n_cond + 0.5, n_cond + 0.5, 0.5]), ax=ax)
    ax.set_xlabel("gid")
    ax.set_ylabel("gid")
    ax.set_title("RDM (1-rho)")

    _plot_pca_panels(fig, gs[2, 0], gs[2, 1], res.pca_explained, res.pca_coef, parula)
    return fig


def _plot_pca_panels(fig, cell_var, cell_coef, explained, coef, parula):
    ax = fig.add_subplot(cell_var)
    n = np.arange(1, explained.size + 1)
    ax.plot(n, explained, "-o", ms=3, label="Individual")
    ax.plot(n, np.cumsum(explained), "-o", ms=3, label="Accumulated")
    ax.set_title("PCA, variance explained")
    ax.legend()
    ax.set_xlabel("# of dimension")
    ax.set_ylabel("% varance explained")

    ax = fig.add_subplot(cell_coef)
    c = np.abs(coef[:, : min(5, coef.shape[1])])
    fig.colorbar(ax.imshow(c, aspect="auto", cmap=parula, extent=[0.5, c.shape[1] + 0.5, c.shape[0] + 0.5, 0.5]), ax=ax)
    ax.set_xlabel("PC")
    ax.set_ylabel("Original dimension")
    ax.set_title("PCA, |coef|")


def plot_state_space_tnc_population(res, *, sampling_rate: float = 100.0, norm_method: str = "zscore"):
    """The 'Population responses' figure of libss/analyze_state_space_TNC.m
    (setfig(2,3), filled row by row): z-scored [time*cond x neuron]
    responses, pairwise distance and RDM (both on the raw input), PCA
    variance explained and |coef|. `res` is a StateSpaceTNCResult."""
    import matplotlib.pyplot as plt

    from .colors import get_parula_cmap

    parula = get_parula_cmap()
    ss = res.ss_rsp
    n_cond = res.rdm.shape[0]
    fig = plt.figure(figsize=(13, 7))
    fig.suptitle(f"Population responses, norm. by {norm_method}")
    gs = fig.add_gridspec(2, 3)

    ax = fig.add_subplot(gs[0, 0])
    fig.colorbar(ax.imshow(ss, aspect="auto", cmap=parula,
                           extent=[0.5, ss.shape[1] + 0.5, ss.shape[0] / sampling_rate, 1 / sampling_rate]), ax=ax)
    ax.set_xlabel("Neuron")
    ax.set_ylabel("Time (tick)")
    ax.set_title(f"{ss.shape[0]} timepoints * {ss.shape[1]} neurons", fontsize=9)

    ax = fig.add_subplot(gs[0, 1])
    ax.plot(np.arange(1, res.pairwise_dist.shape[0] + 1), res.pairwise_dist)
    ax.set_xlabel("Time (a.u.)")
    ax.set_ylabel("Distance")
    ax.set_title(f"Pairwise distance ({res.pairwise_dist.shape[1]} pairs)", fontsize=9)

    ax = fig.add_subplot(gs[0, 2])
    fig.colorbar(ax.imshow(res.rdm, cmap=parula, extent=[0.5, n_cond + 0.5, n_cond + 0.5, 0.5]), ax=ax)
    ax.set_xlabel("gid")
    ax.set_ylabel("gid")
    ax.set_title("RDM (1-rho)")

    _plot_pca_panels(fig, gs[1, 0], gs[1, 1], res.pca_explained, res.pca_coef, parula)
    return fig
