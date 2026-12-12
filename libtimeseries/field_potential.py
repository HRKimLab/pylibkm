"""Port of libtimeseries/plot_field_potential.m."""
import numpy as np

from .align import train2array_fixwin
from .plot_utils import plot_linesep


def _waveforms(a, trigger, start_win, end_win, sub_avg):
    """MATLAB `a(xxS + yyS)` with meshgrid(trigger, start_win:end_win):
    [n_win, n_trigger], trigger is a 1-based sample index."""
    idx = np.arange(start_win, end_win + 1)[:, None] + np.asarray(trigger)[None, :]
    wf = a[idx.astype(int) - 1]
    if sub_avg:
        wf = wf - wf.mean(axis=0, keepdims=True)
    return wf


def plot_field_potential(a_fp, trigger, start_win, end_win, *, realign=False, plot_mode="all",
                         sampling_freq=30000, sub_avg=False, ax=None):
    """Plot field-potential snippets around triggers and pick the best channel.

    a_fp : [n_sample, n_channel]; only the first 4 channels are used, as in
        MATLAB (it hard-codes 4).
    trigger : 1-based sample indices. start_win < 0 < end_win, in samples.
    Triggers whose window falls outside the data are dropped.

    The best channel has the largest 5-95 percentile range (MATLAB
    `prctile`, i.e. numpy method='hazen'); its larger-magnitude end picks
    trough (1, align with min) or peak (2, align with max). With realign,
    each snippet is shifted so that min/max sits on its own index.

    Returns a dict: best_unref_channel (1-based), best_unref_trough_or_peak
    (1 or 2) and, for plot_mode='all', unref_WF [n_win, n_trig, 4] and
    unref_avg_WF [n_win, 4]. plot_mode='best_unref' draws the best channel
    with plot_linesep (separation 300). Plot styling (colours, legend) is
    approximate; the numbers match MATLAB.
    """
    import matplotlib.pyplot as plt

    if not start_win < 0:
        raise ValueError("start_win should be negative")
    if not end_win > 0:
        raise ValueError("end_win should be positive")
    a_fp = np.asarray(a_fp, dtype=float)
    trigger = np.asarray(trigger, dtype=float).ravel()
    x = np.arange(start_win, end_win + 1) / sampling_freq * 1000
    b_v = (trigger + start_win > 0) & (trigger + end_win <= a_fp.shape[0])
    if not b_v.all():
        print(f"plot_field_potential: use {b_v.sum()} out of {b_v.size} triggers")
    trigger = trigger[b_v]

    v_range = np.array([np.percentile(_waveforms(a_fp[:, c], trigger, start_win, end_win, sub_avg),
                                      [5, 95], method="hazen") for c in range(4)])
    best = int(np.argmax(np.diff(v_range, axis=1).ravel()))
    top = int(np.argmax(np.abs(v_range[best]))) + 1  # 1 trough, 2 peak
    wf = _waveforms(a_fp[:, best], trigger, start_win, end_win, sub_avg)
    t_m = (np.argmin(wf, axis=0) if top == 1 else np.argmax(wf, axis=0)) + 1
    t_shift = t_m + start_win - 1 if realign else np.zeros_like(t_m)
    trig2 = trigger + t_shift

    ax = ax or plt.gca()
    info = {}
    if plot_mode == "all":
        cmap = plt.get_cmap("jet")(np.linspace(0, 1, a_fp.shape[1]))[:, :3]
        wfs = np.stack([_waveforms(a_fp[:, c], trig2, start_win, end_win, sub_avg) for c in range(4)], axis=2)
        hs = []
        for c in range(4):
            col = cmap[c] + (1 - cmap[c]) * 0.5  # MATLAB brighter(); approximate
            hs.append(ax.plot(x, wfs[:, :, c], color=col, linewidth=0.5)[0])
            ax.plot(x, wfs[:, :, c].mean(axis=1), color=cmap[c] * 0.5)
        ax.legend(hs, ["CH1", "CH2", "CH3", "CH4"])
        ax.set_title(f"300-7kHz BF, accurate trigger, best: {best + 1} ({'min' if top == 1 else 'max'})", fontsize=8)
        ax.axvline(0, color="k", linestyle=":", linewidth=0.5)
        ax.set_xlabel("Time (ms)")
        info["unref_WF"] = wfs
        info["unref_avg_WF"] = wfs.mean(axis=1)
    elif plot_mode == "best_unref":
        arr, _ = train2array_fixwin(a_fp[:, best], trig2, (start_win, end_win))
        plot_linesep(x, arr.T, 300, ax=ax)
        ax.set_xlabel("Time (ms)")
        ax.set_ylabel("Signal (uW)")
        ax.set_title(f"Best unref CH ({best + 1}), 300-7kHz BF, approx. trigger (drift)", fontsize=8)
    else:
        raise ValueError(f"Unknown plot_mode: {plot_mode}")
    ax.set_xlim(start_win / sampling_freq * 1000, end_win / sampling_freq * 1000)
    info["best_unref_channel"] = best + 1
    info["best_unref_trough_or_peak"] = top
    return info
