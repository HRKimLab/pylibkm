import numpy as np

from .align import train2array_varwin, train2array_varwinmd, ts2array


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


def _histc_bin(x, edges):
    """MATLAB-histc-style bin assignment (0-based): bin k for edges[k] <= x <
    edges[k+1]; an exact match to edges[-1] goes into the last bin. Returns
    -1 for x outside [edges[0], edges[-1]]."""
    x = np.asarray(x, dtype=float)
    edges = np.asarray(edges, dtype=float)
    bin_idx = np.searchsorted(edges, x, side="right") - 1
    bin_idx = np.where(x == edges[-1], edges.size - 1, bin_idx)
    out_of_range = (x < edges[0]) | (x > edges[-1])
    return np.where(out_of_range, -1, bin_idx).astype(int)


def _conv_same_rows(array_2d, kernel):
    """Row-wise convolution matching MATLAB's conv2(A, kernel_row, 'same').

    MATLAB's 'same' centering offset is floor(N/2) samples into the 'full'
    convolution; NumPy's convolve(..., 'same') instead uses floor((N-1)/2),
    which is identical for odd kernel length N but off by one sample for
    even N (our default win_len=60 is even). Slice the 'full' convolution
    directly with MATLAB's offset instead of relying on NumPy's 'same'.
    """
    n_kernel = kernel.size
    offset = n_kernel // 2
    n_time = array_2d.shape[1]
    return np.array([np.convolve(row, kernel, mode="full")[offset : offset + n_time] for row in array_2d])


def compute_rate(
    data_type,
    ts_resp,
    trigger,
    trial_start,
    trial_end,
    *,
    win_len=60,
    base_sub_win=None,
    distance_edge=None,
    array_rsp=None,
    x=None,
):
    """Port of libtimeseries/compute_rate.m (non-MD, single-channel).

    Covers every data_type branch of the MATLAB source: numeric (covariate
    binning), 'timestamp', 'stream'/'stream_2D', 'stream_lineplot'.

    ts_resp : [nTime] stream (real, or complex for 'stream_2D' X+iY coding
        -- see train2array_varwinmd's complex-dtype handling), or a
        [nTrial] timestamp vector for 'timestamp'/numeric-covariate use, or
        already-computed [nTrial, nTime] rate array (non-vector ts_resp with
        numeric data_type).
    trigger, trial_start, trial_end : ms from session start (or
        trial_start/trial_end may be a scalar ms offset relative to
        trigger), same convention as compute_rate_md.
    win_len : int (moving-average window, samples) or {'psp', 'gauss'}
        (fixed convolution kernels), 'timestamp' only.
    base_sub_win : for 'stream'/'stream_2D', either a 2-element window in
        **seconds** for baseline subtraction (shape `(1,2)` or flat `(2,)`),
        or a directly-provided per-trial baseline (shape `(nTrial,)` or
        `(nTrial,1)`). MATLAB disambiguates the two forms by row-vs-column
        orientation (`size(base_sub_win)==[1 2]`); a flat 2-element array has
        no such orientation in NumPy, so it's always treated as the window
        form here (the far more common case) -- if `nTrial==2` and you need
        a genuine per-trial baseline, pass it as a `(2,1)`-shaped column to
        disambiguate. For 'timestamp', only the window form is supported
        (matches the MATLAB source, which never branches on a per-trial
        vector there).
    distance_edge : explicit bin edges for the numeric-data_type branch
        (overrides the auto-generated edges).
    array_rsp, x : pre-computed [nTrial, nTime] array / [nTime] axis (ms) to
        reuse instead of recomputing via ts2array, 'timestamp' only.

    Returns
    -------
    x : array [nTime], seconds (unscaled covariate units for numeric
        data_type, which returns early -- matches the MATLAB source's early
        `return` before the final x/1000 (or x/30000) scaling).
    rate_rsp : array [nTrial, nTime], after smoothing
    array_rsp : array [nTrial, nTime], before smoothing
    base_rate : array [nTrial] or None
    """
    trigger = np.asarray(trigger, dtype=float).ravel()
    n_trial = trigger.size
    b_plot_raw_ch = False
    base_rate = None

    if base_sub_win is not None:
        base_sub_win = np.asarray(base_sub_win, dtype=float)
        if base_sub_win.shape in ((1, 2), (2,)):
            # x in this function is milliseconds, not seconds.
            base_sub_win = np.round(base_sub_win * 1000)

    if win_len is None:
        off_win_len = 0
    elif isinstance(win_len, str):
        # MATLAB sets off_win_len = win_len (the string itself) here, which
        # would do char-array arithmetic against trial_start/trial_end and
        # produce nonsense. We use the intended margin instead: the kernel
        # half-width (150 samples) shared by both the 'psp' and 'gauss'
        # kernels below, so smoothing doesn't get cut off at trial edges.
        # See CLAUDE.md "Known deviations".
        off_win_len = 150
    else:
        off_win_len = win_len

    if not isinstance(data_type, str):
        # data_type is a numeric array of x(t) (e.g. animal position); bin
        # y(t) = ts_resp(t) into x(t) bins.
        data_type = np.asarray(data_type, dtype=float)
        ts_resp = np.asarray(ts_resp)
        if ts_resp.ndim <= 1 or (ts_resp.ndim == 2 and min(ts_resp.shape) == 1):
            ts_resp = ts_resp.ravel()
            array_xt, _t1 = train2array_varwin(data_type, trigger, trial_start, trial_end)
            if data_type.size == ts_resp.size:
                array_yt, _t2 = train2array_varwin(ts_resp, trigger, trial_start, trial_end)
            else:
                _, array_yt, _ = ts2array(ts_resp, trigger, trial_start, trial_end)

            x_range = (np.nanmin(array_xt), np.nanmax(array_xt))
            if distance_edge is not None:
                x_edge = np.asarray(distance_edge, dtype=float)
            elif (x_range[1] - x_range[0]) > 30:
                x_edge = np.arange(round(x_range[0]) - 1, round(x_range[1]) + 2)
            else:
                x_edge = np.linspace(round(x_range[0]) - 1, round(x_range[1]) + 1, 50)

            n_edge = x_edge.size
            x_out = x_edge + (x_edge[1] - x_edge[0]) / 2
            rate_rsp = np.full((n_trial, n_edge), np.nan)
            for i_t in range(n_trial):
                bin_idx = _histc_bin(array_xt[i_t], x_edge)
                for i_b in range(n_edge):
                    y_vals = array_yt[i_t, bin_idx == i_b]
                    rate_rsp[i_t, i_b] = np.nanmean(y_vals) if y_vals.size else np.nan
            return x_out, rate_rsp, array_rsp, base_rate
        else:
            # ts_resp is already a data array (e.g. a psth) and data_type is
            # the already-aligned time axis.
            return data_type, np.asarray(ts_resp, dtype=float), array_rsp, base_rate

    if data_type == "timestamp":
        if array_rsp is not None and x is not None:
            array_rsp = np.asarray(array_rsp, dtype=float)
            x = np.asarray(x, dtype=float)
            if array_rsp.shape[1] != x.shape[0]:
                raise ValueError("array_rsp should be [n_trial, n_timepoints]")
        else:
            trial_start_arr = np.asarray(trial_start, dtype=float).ravel()
            trial_end_arr = np.asarray(trial_end, dtype=float).ravel()
            x, array_rsp, _n_resp = ts2array(
                ts_resp, trigger, trial_start_arr - off_win_len, trial_end_arr + off_win_len
            )

        trial_start_ravel = np.asarray(trial_start, dtype=float).ravel()
        trial_end_ravel = np.asarray(trial_end, dtype=float).ravel()
        if (
            trial_start_ravel.size == 1
            and trial_end_ravel.size == 1
            and (trial_end_ravel.item() - trial_start_ravel.item()) <= 200
        ):
            rate_rsp = array_rsp * 1000
        elif not isinstance(win_len, str):
            smooth_window = np.ones(win_len) / win_len
            rate_rsp = _conv_same_rows(array_rsp, smooth_window) * 1000
        elif win_len == "psp":
            t = np.arange(0, 151)
            kn = (1 - np.exp(-t)) * np.exp(-t / 20)
            kn = np.concatenate([np.zeros(150), kn])
            smooth_window = kn / kn.sum() * 1000
            rate_rsp = _conv_same_rows(array_rsp, smooth_window)
        elif win_len == "gauss":
            t = np.arange(-150, 151)
            kn = np.exp(-((t / 100) ** 2))
            smooth_window = kn / kn.sum() * 1000
            rate_rsp = _conv_same_rows(array_rsp, smooth_window)
        else:
            raise ValueError(f"Unknown win_len: {win_len}")

        if off_win_len > 0:
            x = x[off_win_len:-off_win_len]
            array_rsp = array_rsp[:, off_win_len:-off_win_len]
            rate_rsp = rate_rsp[:, off_win_len:-off_win_len]

        if base_sub_win is not None:
            b_win = (x >= base_sub_win[0]) & (x < base_sub_win[1])
            base_rate = np.mean(rate_rsp[:, b_win], axis=1)
            rate_rsp = rate_rsp - base_rate[:, None]

    elif data_type in ("stream", "stream_2D"):
        array_rsp, x = train2array_varwin(ts_resp, trigger, trial_start, trial_end)
        if base_sub_win is not None:
            if base_sub_win.shape in ((1, 2), (2,)):
                lo, hi = base_sub_win.ravel()
                b_win = (x >= lo) & (x < hi)
                base_rate = np.nanmean(array_rsp[:, b_win], axis=1)
            elif base_sub_win.shape[0] == array_rsp.shape[0]:
                base_rate = base_sub_win
            else:
                raise ValueError("Unknown base_sub_win type")
            array_rsp = array_rsp - base_rate[:, None]
        rate_rsp = array_rsp

    elif data_type == "stream_lineplot":
        b_plot_raw_ch = True
        array_rsp, x = train2array_varwin(ts_resp, trigger, trial_start, trial_end)
        rate_rsp = array_rsp

    else:
        raise ValueError(f"Unknown data_type: {data_type}")

    x = x / 30000 if b_plot_raw_ch else x / 1000
    return x, rate_rsp, array_rsp, base_rate


def compute_psth(ts_resp, trigger, trial_start, trial_end, hist_bin):
    """Port of libtimeseries/compute_psth.m: histogram-based PSTH.

    Returns
    -------
    n_hist : array [nBin] event counts per hist_bin-ms bin (summed over
        trials)
    hist_edges : array [nBin] bin edges, seconds
    """
    trigger = np.asarray(trigger, dtype=float).ravel()
    trial_start = np.asarray(trial_start, dtype=float).ravel()
    trial_end = np.asarray(trial_end, dtype=float).ravel()
    ts_resp = np.asarray(ts_resp, dtype=float).ravel()

    # trial_start/trial_end here are scalars (as in the MATLAB usage of
    # compute_psth.m from plot_timecourse.m's 'hist' psth_type branch).
    t_start = float(trial_start[0])
    t_end = float(trial_end[0])
    hist_edges = np.arange(t_start, t_end + hist_bin, hist_bin) / 1000.0

    n_hist = np.zeros(hist_edges.size)
    if ts_resp.size and trigger.size:
        x, array_rsp, _n_resp = ts2array(ts_resp, trigger, trial_start, trial_end)
        x = x / 1000.0
        array_x = np.tile(x, (array_rsp.shape[0], 1))
        # MATLAB's logical(array_rsp) would error on the NaN cells ts2array
        # leaves outside each trial's own window (when trials have unequal
        # windows); treat those as "not an event" instead of reproducing
        # that crash.
        event_times = array_x[array_rsp == 1]
        bin_idx = _histc_bin(event_times, hist_edges)
        for b in bin_idx[bin_idx >= 0]:
            n_hist[b] += 1

    return n_hist, hist_edges


def ts2rate(ts, onset, offset):
    """Port of libtimeseries/ts2rate.m: event rate (Hz) within [onset, offset) windows."""
    ts = np.asarray(ts, dtype=float).ravel()
    onset = np.asarray(onset, dtype=float).ravel()
    offset = np.asarray(offset, dtype=float).ravel()
    # comparisons against NaN onset/offset are always False in both MATLAB
    # and NumPy, and the final division propagates NaN -- no special-casing
    # needed, matches MATLAB's per-trial loop exactly.
    counts = np.array([np.count_nonzero((ts >= o) & (ts < e)) for o, e in zip(onset, offset)], dtype=float)
    return counts / (offset - onset) * 1000.0


def stream2rate(stream, onset, offset, func=np.nanmean):
    """Port of libtimeseries/stream2rate.m: reduce stream[onset:offset] (1-based,
    inclusive) per trial via `func`. onset/offset are 1-based sample indices."""
    stream = np.asarray(stream, dtype=float).ravel()
    onset = np.asarray(onset, dtype=float).ravel()
    offset = np.asarray(offset, dtype=float).ravel()
    n_trial = onset.size
    n_time = stream.size

    rate = np.full(n_trial, np.nan)
    for i_t in range(n_trial):
        o, e = onset[i_t], offset[i_t]
        if np.isnan(o) or np.isnan(e):
            continue
        if o > n_time or e > n_time:
            continue
        # MATLAB indexes 1-based (no lower-bound guard, would error on
        # onset < 1); guard here too rather than let Python silently
        # wrap around on a negative slice index.
        if o < 1:
            continue
        rate[i_t] = func(stream[int(o) - 1 : int(e)])
    return rate


def conv2rate(ch_type, ch_data, onset, offset):
    """Port of libtimeseries/conv2rate.m: dispatch to ts2rate/stream2rate by ch_type."""
    if ch_type == "timestamp":
        return ts2rate(ch_data, onset, offset)
    elif ch_type == "stream":
        return stream2rate(ch_data, onset, offset)
    else:
        raise ValueError(f"Unknown conversion mode: {ch_type}")
