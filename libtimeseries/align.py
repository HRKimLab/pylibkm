import numpy as np


def train2array_varwinmd(train, t_event, t_on, t_off, dim_type: str = "TNE"):
    """Port of libtimeseries/train2array_varwinMD.m.

    Align a multi-channel stream `train` ([nTime, nNeuron], sample-indexed,
    row 0 == sample 1 in the MATLAB 1-based convention) to a set of events.

    Parameters
    ----------
    train : array [nTime, nNeuron]
    t_event : array [nEvent] of 1-based sample indices
    t_on, t_off : array [nEvent] (or scalar offset relative to t_event) of
        1-based sample indices marking each trial's window
    dim_type : {'TNE', 'TNC', 'TEN', 'TCN'}
        'TNE'/'TNC' -> output [nTimeWin, nNeuron, nEvent]
        'TEN'/'TCN' -> output [nTimeWin, nEvent, nNeuron]

    Returns
    -------
    ar_aligned : array
    t_time : array [nTimeWin] of offsets (in samples) relative to t_event
    """
    train = np.asarray(train, dtype=float)
    if train.ndim == 1:
        train = train[:, None]
    n_time_train, n_neuron = train.shape

    t_event = np.round(np.asarray(t_event, dtype=float).ravel())
    t_on = np.asarray(t_on, dtype=float).ravel()
    t_off = np.asarray(t_off, dtype=float).ravel()

    if t_on.size == 1:
        t_on = t_event + t_on.item()
    if t_off.size == 1:
        t_off = t_event + t_off.item()
    t_on = np.round(t_on)
    t_off = np.round(t_off)

    n_event = t_event.size
    if t_on.size != n_event or t_off.size != n_event:
        raise ValueError("the size of t_event, t_on, t_off should be same")

    valid = ~np.isnan(t_event) & ~np.isnan(t_on) & ~np.isnan(t_off)
    if not np.all(t_off[valid] >= t_on[valid]):
        raise ValueError("t_off should be >= t_on for all valid events")

    x_lo = np.min(t_on - t_event)
    x_hi = np.max(t_off - t_event)
    t_time = np.arange(x_lo, x_hi + 1)
    n_win = t_time.size

    if dim_type in ("TEN", "TCN"):
        ar_aligned = np.full((n_win, n_event, n_neuron), np.nan)
    elif dim_type in ("TNE", "TNC"):
        ar_aligned = np.full((n_win, n_neuron, n_event), np.nan)
    else:
        raise ValueError(f"Unknown dim_type: {dim_type}")

    for i_e in range(n_event):
        if not valid[i_e]:
            continue
        idx_train = np.arange(t_on[i_e], t_off[i_e] + 1)  # 1-based sample indices
        idx_array = (idx_train - t_event[i_e]) - x_lo  # 0-based position in ar_aligned

        in_bounds = (idx_train >= 1) & (idx_train <= n_time_train)
        idx_train = idx_train[in_bounds]
        idx_array = idx_array[in_bounds]

        rows0 = (idx_train - 1).astype(int)
        cols0 = idx_array.astype(int)

        if dim_type in ("TEN", "TCN"):
            ar_aligned[cols0, i_e, :] = train[rows0, :]
        else:
            ar_aligned[cols0, :, i_e] = train[rows0, :]

    return ar_aligned, t_time
