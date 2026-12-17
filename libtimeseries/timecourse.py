# Main entry point (plot_timecourse_md) -- see CLAUDE.md for the ms-vs-second
# time convention, the 1-based grpid/NaN convention, and the [Time,Neuron,Group]
# -> [Time,Cond,Neuron] axis swap done below before calling analyze_state_space.
from dataclasses import dataclass

import numpy as np

from .avggrp import PsthMD, compute_avggrp_tnc
from .plotting import plot3_tcn, plot_psma_md, plot_raster_image, plot_two_neuron_trajectory
from .rate import compute_rate_md
from .statespace import StateSpaceResult, analyze_state_space


@dataclass
class TimecourseMDResult:
    psth: PsthMD
    state_space: StateSpaceResult | None = None
    axes: object = None


def plot_timecourse_md(
    data_type: str,
    ts_resp,
    trigger,
    trial_start,
    trial_end,
    grp=None,
    *,
    base_sub_win=None,
    grp_lim: int = 10,
    valid_x_crit: float = 0.5,
    resample_bin: int = 10,
    sampling_rate: float = 1000.0,
    plot: bool = True,
    show_individual: bool = False,
    norm_method: str = "zscore",
    x_base=(-1.0, 0.0),
    traj_cmap=None,
    scolor=None,
    ssize: int = 10,
) -> TimecourseMDResult:
    """Port of plot_timecourseMD.m for data_type in {'stream', 'stream_2D'}.

    ('timestamp' is not implemented in the MATLAB MD version either.)

    Computes the psth struct (compute_rateMD -> compute_avggrpTNC) and, if
    plot=True, dispatches to a plot matching the neuron count:
      - nNeuron == 1: raster/image + single-neuron mean +/- SEM PSTH
      - nNeuron == 2: per-trial 2D trajectory in raw (array_rsp) space,
        colored by group, with trigger/start/end markers (plot_mxmygrp_tr)
      - nNeuron > 2: analyze_state_space (PCA) + plot3_tcn trajectory plot

    Statistical-testing (test_diff/roc) from the MATLAB source is out of
    scope for this port.
    """
    if data_type not in ("stream", "stream_2D"):
        raise NotImplementedError(f"plot_timecourse_md: data_type={data_type!r} not implemented")

    trigger_arr = np.asarray(trigger, dtype=float).ravel()
    n_trial = trigger_arr.size
    if grp is None:
        grp = np.ones(n_trial)

    x, rate_rsp, array_rsp, _base_rate = compute_rate_md(
        data_type,
        ts_resp,
        trigger,
        trial_start,
        trial_end,
        base_sub_win=base_sub_win,
        sampling_rate=sampling_rate,
    )
    psth = compute_avggrp_tnc(
        x,
        rate_rsp,
        grp,
        grp_lim=grp_lim,
        valid_x_crit=valid_x_crit,
        resample_bin=resample_bin,
    )
    psth.array_rsp = array_rsp

    n_neuron = psth.mean.shape[1]
    state_space = None
    axes = None

    if plot:
        if n_neuron == 1:
            axes = _plot_single_neuron(psth)
        elif n_neuron == 2:
            axes = plot_two_neuron_trajectory(
                psth,
                ts_resp,
                trigger,
                trial_start,
                trial_end,
                sampling_rate=sampling_rate,
                scolor=scolor,
                ssize=ssize,
            )
        else:
            dt = psth.x[1] - psth.x[0] if psth.x.size > 1 else 1.0 / sampling_rate
            # compute_avggrp_tnc's mean is [Time, Neuron, Group];
            # analyze_state_space wants [Time, Cond, Neuron].
            rsp_tcn = psth.mean.transpose(0, 2, 1)
            # MATLAB: analyze_state_space(..., 'traj_cmap', cmap) draws both the
            # 'Population responses' figure and the low-D trajectory.
            state_space = analyze_state_space(
                rsp_tcn,
                tick_time=psth.x,
                x_base=x_base,
                rate_rsp=psth.rate_rsp,
                grpid=psth.grpid,
                grp_label=[str(g) for g in psth.gname],
                norm_method=norm_method,
                show_individual=show_individual,
                sampling_rate=1.0 / dt,
                plot=True,
                traj_cmap=traj_cmap if traj_cmap is not None else psth.cmap,
            )
            axes = state_space.ax_traj

    return TimecourseMDResult(psth=psth, state_space=state_space, axes=axes)


def _plot_single_neuron(psth: PsthMD):
    import matplotlib.pyplot as plt

    fig, (ax_raster, ax_psth) = plt.subplots(2, 1, sharex=True, gridspec_kw={"height_ratios": [0.7, 0.3]})
    trial_data = psth.array_rsp[:, 0, :].T  # [nTrial, nTime]
    order = np.argsort(np.where(np.isnan(psth.grpid), np.inf, psth.grpid))
    plot_raster_image(psth.x, trial_data[order, :], ax=ax_raster)
    plot_psma_md(psth, i_neuron=0, ax=ax_psth)
    ax_psth.set_ylabel("Response")
    fig.tight_layout()
    return np.array([ax_raster, ax_psth])
