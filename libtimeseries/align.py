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
    train = np.asarray(train)
    # preserve complex dtype (used by the non-MD 'stream_2D' convention, where
    # a single channel encodes X+iY) instead of silently discarding the
    # imaginary part via a forced float cast
    train = train.astype(complex) if np.iscomplexobj(train) else train.astype(float)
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

    # MATLAB's min/max silently ignore NaN (unlike sum/mean); use nanmin/
    # nanmax so a NaN (invalid) event doesn't poison the whole window.
    x_lo = np.nanmin(t_on - t_event)
    x_hi = np.nanmax(t_off - t_event)
    t_time = np.arange(x_lo, x_hi + 1)
    n_win = t_time.size

    fill_dtype = complex if np.iscomplexobj(train) else float
    if dim_type in ("TEN", "TCN"):
        ar_aligned = np.full((n_win, n_event, n_neuron), np.nan, dtype=fill_dtype)
    elif dim_type in ("TNE", "TNC"):
        ar_aligned = np.full((n_win, n_neuron, n_event), np.nan, dtype=fill_dtype)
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


def train2array_varwin(train, t_event, t_on, t_off):
    """Port of libtimeseries/train2array_varwin.m (single-channel, non-MD).

    train : array [nTime] (a single stream)
    t_event, t_on, t_off : array [nEvent] (t_on/t_off may be a scalar offset
        relative to t_event), same convention as train2array_varwinmd.

    Returns
    -------
    ar_aligned : array [nEvent, nTimeWin] -- note the [nTrial, nTime] axis
        order matches the MATLAB non-MD convention (see CLAUDE.md), which is
        transposed relative to train2array_varwinmd's [nTimeWin, ...] output.
    t_time : array [nTimeWin]

    Implemented as a thin wrapper around train2array_varwinmd (dim_type
    'TEN'), which already implements the identical per-event alignment loop
    for a single channel -- no need to re-derive it here.
    """
    ar_tw1, t_time = train2array_varwinmd(train, t_event, t_on, t_off, dim_type="TEN")
    ar_aligned = ar_tw1[:, :, 0].T  # [nWin, nEvent, 1] -> [nEvent, nWin]
    return ar_aligned, t_time


def train2array_fixwin(train, t_event, t_xlim):
    """Port of libtimeseries/train2array_fixwin.m.

    train : array [nTime] (a single stream); t_event is a 1-based sample
        index into train, matching the convention used throughout this
        module (train2array_varwin, train2array_varwinmd).
    t_event : array [nEvent] of event timestamps (1-based sample indices)
    t_xlim : (t_lo, t_hi) tick range relative to t_event, t_hi > t_lo

    Returns
    -------
    ar_aligned : array [nEvent, nTimeWin]
    t_time : array [nTimeWin]
    """
    train = np.asarray(train, dtype=float).ravel()
    t_event = np.asarray(t_event, dtype=float).ravel()
    t_lo, t_hi = t_xlim
    if not t_hi > t_lo:
        raise ValueError("t_xlim should be two elements with increasing order")

    t_time = np.arange(t_lo, t_hi + 1)
    # index array: rows are events, cols are the time offsets. 1-based
    # sample index into the (as yet unpadded) train.
    i_onset_aligned = np.round(t_time[None, :] + t_event[:, None]).astype(int)

    pad_before = max(int(-t_lo), 0)
    pad_after = max(int(t_hi), 0)
    stuffed_train = np.concatenate(
        [np.full(pad_before, np.nan), train, np.full(pad_after, np.nan)]
    )

    # + pad_before shifts the 1-based train index into the padded array
    # (still 1-based); -1 converts that to a 0-based Python index.
    i_onset_aligned = i_onset_aligned + pad_before - 1
    ar_aligned = stuffed_train[i_onset_aligned]
    return ar_aligned, t_time


def ts2array(ts_resp, trigger, trial_start, trial_end):
    """Port of libtimeseries/ts2array.m: timestamp -> trial-based binary array.

    All units are milliseconds. Redundant/duplicate timestamps in ts_resp
    are not double-counted per bin (matches MATLAB's assignment semantics).

    Drops the MATLAB source's interactive-desktop memory-size guard
    (`memory`, `log4m` warnings/error) -- not meaningful outside MATLAB.

    Returns
    -------
    x : array [nTimeWin] time offsets (ms) relative to trigger
    array_rsp : array [nTrial, nTimeWin], 0 in the valid trial window and 1
        at each event ms-bin (NaN elsewhere / for invalid trials)
    n_resp : array [nTrial] count of events per trial (NaN if invalid)
    """
    trigger = np.asarray(trigger, dtype=float).ravel()
    trial_start = np.asarray(trial_start, dtype=float).ravel()
    trial_end = np.asarray(trial_end, dtype=float).ravel()
    ts_resp = np.asarray(ts_resp, dtype=float).ravel()

    n_trial = trigger.size
    if trigger.size == 0 or trial_start.size == 0 or trial_end.size == 0:
        return np.array([]), np.array([]), np.array([])

    if trial_start.size == 1:
        trial_start = trigger + trial_start.item()
    if trial_end.size == 1:
        trial_end = trigger + trial_end.item()

    if not (trial_start.shape == trial_end.shape == trigger.shape):
        raise ValueError("The size of trigger, trial_start, and trial_end should be same")

    ts_resp = np.round(ts_resp)
    trigger = np.round(trigger)
    trial_start = np.round(trial_start)
    trial_end = np.round(trial_end)

    # MATLAB's min/max silently ignore NaN (unlike sum/mean); use nanmin/
    # nanmax so a NaN (invalid) trial doesn't poison the whole window.
    x_lb = np.nanmin(trial_start - trigger)
    x_hb = np.nanmax(trial_end - trigger)
    max_len = int(x_hb - x_lb + 1)

    x = np.arange(x_lb, x_hb + 1)

    array_rsp = np.full((n_trial, max_len), np.nan)
    n_resp = np.full(n_trial, np.nan)

    for i_t in range(n_trial):
        if np.isnan(trigger[i_t]) or np.isnan(trial_start[i_t]) or np.isnan(trial_end[i_t]):
            continue
        in_window = (x >= trial_start[i_t] - trigger[i_t]) & (x <= trial_end[i_t] - trigger[i_t])
        array_rsp[i_t, in_window] = 0
        ts_aligned = ts_resp[(ts_resp >= trial_start[i_t]) & (ts_resp <= trial_end[i_t])] - trigger[i_t]
        idx = (ts_aligned - x_lb).astype(int)
        array_rsp[i_t, idx] = 1
        n_resp[i_t] = ts_aligned.size

    return x, array_rsp, n_resp
