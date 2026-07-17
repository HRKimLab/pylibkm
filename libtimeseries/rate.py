import numpy as np

from .align import train2array_varwinmd


def compute_rate_md(
    data_type: str,
    ts_resp,
    trigger,
    trial_start,
    trial_end,
    *,
    base_sub_win=None,
    sampling_rate: float = 1000.0,
):
    """Port of libtimeseries/compute_rateMD.m, 'stream'/'stream_2D' branch only.

    ('timestamp' and numeric data_type raise NotImplementedError, mirroring
    the `error(...)` stubs still present in the MATLAB source.)

    ts_resp : array [nTime, nNeuron], sampled at `sampling_rate` Hz, sample 0 == t=0
    trigger, trial_start, trial_end : ms from the start of the session (or
        trial_start/trial_end may be a scalar ms offset relative to trigger)

    Returns
    -------
    x : array [nTimeWin] time axis in seconds
    rate_rsp : array [nTimeWin, nNeuron, nTrial] (== array_rsp; no smoothing for stream)
    array_rsp : same as rate_rsp before baseline subtraction context
    base_rate : array [1, nNeuron, nTrial] or None
    """
    if data_type not in ("stream", "stream_2D"):
        raise NotImplementedError(f"compute_rate_md: data_type={data_type!r} not implemented for MD")

    trigger = np.asarray(trigger, dtype=float).ravel()
    trial_start = np.asarray(trial_start, dtype=float).ravel()
    trial_end = np.asarray(trial_end, dtype=float).ravel()

    t_event = np.round(trigger / 1000.0 * sampling_rate)
    t_on = np.round(trial_start / 1000.0 * sampling_rate)
    t_off = np.round(trial_end / 1000.0 * sampling_rate)

    array_rsp, x = train2array_varwinmd(ts_resp, t_event, t_on, t_off, dim_type="TNE")
    x = x / sampling_rate

    base_rate = None
    if base_sub_win is not None:
        base_sub_win = np.asarray(base_sub_win, dtype=float)
        if base_sub_win.shape == (1, 2) or base_sub_win.shape == (2,):
            lo, hi = base_sub_win.ravel()
            b_win = (x >= lo) & (x < hi)
            base_rate = np.nanmean(array_rsp[b_win, :, :], axis=0, keepdims=True)
        elif base_sub_win.shape[0] == array_rsp.shape[2]:
            base_rate = base_sub_win
        else:
            raise ValueError("Unknown base_sub_win type")
        array_rsp = array_rsp - base_rate

    rate_rsp = array_rsp  # no smoothing for continuous stream data
    return x, rate_rsp, array_rsp, base_rate
