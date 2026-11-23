# pylibkm test report: MATLAB-parity testing

Updated 2026-07-20. Covers `tests/libtimeseries/test_vs_matlab.py` as of the current
working tree (52 tests, 52 passing) plus the visual comparison in `demo/`.

## Methodology

Every ported function is checked against **real MATLAB output**, not just
internal consistency. The pattern is the same throughout:

1. In MATLAB (via the `mcp__matlab__evaluate_matlab_code` tool, against
   `Z:\km_lab\libkm` on the MATLAB path), seed the RNG with a fixed value,
   generate synthetic input data, call the original `.m` function, and
   `save()` both the inputs and MATLAB's outputs to a `.mat` file under
   `tests/fixtures/`.
2. In Python, `scipy.io.loadmat` the same fixture, call the ported function
   with the *exact same inputs*, and assert the outputs match MATLAB's via
   `numpy.testing.assert_allclose` (`equal_nan=True` where NaN is a
   meaningful value, not a bug).
3. Tolerances are tight (`rtol`/`atol` between `1e-6` and `1e-10`) except
   where a genuine floating-point accumulation difference between MATLAB
   and NumPy's reduction order justifies loosening it slightly (noted
   inline in the test file where that happens).

Four fixture-generation batches exist. `synthetic_input.mat` and its
`ref_align_rate.mat`/`ref_avggrp.mat`/`ref_tcn2ss.mat`/`ref_statespace.mat`/
`ref_pca.mat` siblings (the MD-pipeline tests) predate this testing round —
they were generated in an earlier session and I don't have that session's
exact MATLAB script in this context, only the fixture files themselves and
what they contain (inspected directly below). Everything else was generated
in this round; exact scripts are reproduced below so they can be re-run
verbatim.

## Batch: MD pipeline (`rng` seed unknown, pre-existing fixture)

`synthetic_input.mat`: `ts_resp` is `[5000, 6]` (6 simulated neurons,
5000 samples), `trigger` is `[40, 1]` (e.g. `[524.0254, 549.4705,
580.2389, 656.3531, 730.509, 845.5237, ...]`), `trial_start=-300`,
`trial_end=300`, `grp` is `[40, 1]` with values `{1, 2}` (e.g.
`[2, 2, 1, 1, 2, 2, 2, 2, 1, 1, ...]`).

| Test | MATLAB call | Python call |
|---|---|---|
| `test_train2array_varwinmd_matches_matlab` | `[arAligned, tTime] = train2array_varwinMD(ts_resp, t_event, t_on, t_off)` | `train2array_varwinmd(ts_resp, t_event, t_on, t_off)` |
| `test_compute_rate_md_matches_matlab` | `[x, rate_rsp, array_rsp] = compute_rateMD('stream', ts_resp, trigger, trial_start, trial_end)` | `compute_rate_md("stream", ts_resp, trigger, trial_start, trial_end, sampling_rate=1000.0)` |
| `test_compute_avggrp_tnc_matches_matlab` | `psth = compute_avggrpTNC(x, rate_rsp, grp)` | `compute_avggrp_tnc(x, rate_rsp, grp)` |
| `test_tcn2ss_matches_matlab` | `ss = TCN2ss(rspTCN)`, `back = ss2TCN(ss, size(rspTCN))` | `tcn2ss(rsp_tcn)`, `ss2tcn(ss, rsp_tcn.shape)` |
| `test_analyze_state_space_matches_matlab` | `analyze_state_space(rspTCN, tick_Time, ...)` (z-score, distances, RSA, PCA) | `analyze_state_space(rsp_tcn, tick_time=..., x_base=(-1.0, 0.0), ...)` |

## Batch: non-MD compute pipeline, `rng(0)`

Exact MATLAB script (`tests/fixtures/synthetic_input_nonmd.mat`,
`ref_nonmd_align_rate.mat`, `ref_nonmd_avggrp.mat`):

```matlab
addpath(genpath('Z:\km_lab\libkm'));
rng(0);

nTime = 5000;
ts_resp_stream = randn(1,nTime);
ts_resp_complex = randn(1,nTime) + 1i*randn(1,nTime);
nSpk = 150;
ts_resp_ts = sort(unique(randi([1 nTime], nSpk, 1)));   % -> 147 unique spikes
covariate = cumsum(randn(1,nTime)*2);

trigger = [500;1200;2100;3300;4200];
trial_start = -300;
trial_end = 300;
grp = [1;2;1;2;1];
win_len = 60;
hist_bin = 50;

[arVarwin, tVarwin]           = train2array_varwin(ts_resp_stream, trigger, trial_start, trial_end);
[arFixwin, tFixwin]           = train2array_fixwin(ts_resp_stream, trigger, [trial_start trial_end]);
[x_ts2arr, arr_ts2arr, n_resp] = ts2array(ts_resp_ts, trigger, trial_start-win_len, trial_end+win_len);
[x_stream, rate_stream, array_stream, base_stream] = compute_rate('stream', ts_resp_stream, trigger, trial_start, trial_end);
[x_s2d, rate_s2d, array_s2d, base_s2d]              = compute_rate('stream_2D', ts_resp_complex, trigger, trial_start, trial_end);
[x_ts, rate_ts, array_ts, base_ts]                  = compute_rate('timestamp', ts_resp_ts, trigger, trial_start, trial_end, 'win_len', win_len);
[x_num, rate_num, array_num, base_num]              = compute_rate(covariate, ts_resp_stream, trigger, trial_start, trial_end);
[nHist, histEdges]            = compute_psth(ts_resp_ts, trigger, trial_start, trial_end, hist_bin);
psth                          = compute_avggrp(x_stream, rate_stream, grp);
```

Observed MATLAB output shapes (`disp(size(...))`): `arVarwin`/`arFixwin`/
`rate_stream`/`rate_ts` all `[5, 601]`, `rate_num` (covariate-binned)
`[5, 142]`, `nHist' = [11 5 8 6 7 9 10 8 6 4 5 9 0]` summing to 88 total
spikes across the 5 trial windows.

| Test | Python call | Compares |
|---|---|---|
| `test_train2array_varwin_matches_matlab` | `train2array_varwin(ts_resp_stream, trigger, trial_start, trial_end)` | `ar`, `t_time` vs `arVarwin`, `tVarwin` |
| `test_train2array_fixwin_matches_matlab` | `train2array_fixwin(ts_resp_stream, trigger, (trial_start, trial_end))` | vs `arFixwin`, `tFixwin` |
| `test_ts2array_matches_matlab` | `ts2array(ts_resp_ts, trigger, trial_start-win_len, trial_end+win_len)` | vs `x_ts2arr`, `arr_ts2arr`, `n_resp` |
| `test_compute_rate_stream_matches_matlab` | `compute_rate("stream", ts_resp_stream, trigger, trial_start, trial_end)` | vs `x_stream`, `rate_stream`, `array_stream` |
| `test_compute_rate_stream_2d_matches_matlab` | `compute_rate("stream_2D", ts_resp_complex, ...)` | `.real`/`.imag` vs `rate_s2d_real/imag`, `array_s2d_real/imag` |
| `test_compute_rate_timestamp_matches_matlab` | `compute_rate("timestamp", ts_resp_ts, trigger, trial_start, trial_end, win_len=60)` | vs `x_ts`, `rate_ts`, `array_ts` |
| `test_compute_rate_numeric_matches_matlab` | `compute_rate(covariate, ts_resp_stream, trigger, trial_start, trial_end)` | vs `x_num`, `rate_num` |
| `test_compute_psth_matches_matlab` | `compute_psth(ts_resp_ts, trigger, trial_start, trial_end, hist_bin)` | vs `nHist`, `histEdges` |
| `test_compute_avggrp_matches_matlab` | `compute_avggrp(x_stream, rate_stream, grp)` | `.x/.mean/.std/.sem/.numel/.rate_rsp/.grpid/.gname/.gnumel/.idx_sorted_by_num` vs `psth`'s fields |
| `test_compute_avggrp_percentile_estimator_matches_matlab` | `compute_avggrp(x, rate_rsp, grp, estimator=25)` | vs `mean_p25` (from the `rng(1)` batch, reusing this batch's clean stream data) |
| `test_compute_rate_numeric_distance_edge_matches_matlab` | `compute_rate(covariate, ts_resp_stream, ..., distance_edge=custom_edges)` | vs `x_de`, `rate_de` (from the `rng(1)` batch) |

## Batch: edge cases, `rng(1)`

Exact MATLAB script (`tests/fixtures/ref_nonmd_edge.mat`) — a 5-trial
dataset where **trial 3's trigger is `NaN`** (tests invalid-trial
exclusion), plus targeted calls for options not exercised above:

```matlab
rng(1);
ts_resp_stream1 = randn(1,nTime);          % nTime=5000, same as above
ts_resp_ts1 = sort(unique(randi([1 nTime], 150, 1)));   % -> 147 unique

trigger1 = [500;1200;NaN;3300;4200];
trial_start1 = -300; trial_end1 = 300;
grp1 = [1;2;NaN;2;1];

[arVarwin1, tVarwin1] = train2array_varwin(ts_resp_stream1, trigger1, trial_start1, trial_end1);
[x_ts2arr1, arr_ts2arr1, n_resp1] = ts2array(ts_resp_ts1, trigger1, trial_start1-60, trial_end1+60);
[x_stream1, rate_stream1, array_stream1] = compute_rate('stream', ts_resp_stream1, trigger1, trial_start1, trial_end1);
[x_ts1, rate_ts1, array_ts1] = compute_rate('timestamp', ts_resp_ts1, trigger1, trial_start1, trial_end1, 'win_len', 60);
psth_nan = compute_avggrp(x_stream1, rate_stream1, grp1);

[x_bsw, rate_bsw, array_bsw, base_bsw] = compute_rate('stream', ts_resp_stream1, trigger1, trial_start1, trial_end1, ...
    'base_sub_win', [-0.25 -0.1]);
per_trial_base = [0.1; -0.2; 0.05; 0.3; -0.1];
[x_bsw2, rate_bsw2, array_bsw2, base_bsw2] = compute_rate('stream', ts_resp_stream1, trigger1, trial_start1, trial_end1, ...
    'base_sub_win', per_trial_base);
[x_slp, rate_slp, array_slp] = compute_rate('stream_lineplot', ts_resp_stream1, trigger1, trial_start1, trial_end1);

trial_start_short = -50; trial_end_short = 50;
trigger_clean = [500;1200;2100;3300;4200];   % no NaN, for the short-window no-smoothing branch
[x_short, rate_short, array_short] = compute_rate('timestamp', ts_resp_ts1, trigger_clean, trial_start_short, trial_end_short, 'win_len', 60);
```

Observed: `base_bsw' = [0.0259, -0.0296, NaN, -0.0260, 0.0028]` (trial 3
correctly NaN from the invalid trigger); `base_bsw2' = [0.1, -0.2, 0.05,
0.3, -0.1]` (the directly-supplied per-trial vector passed straight
through, confirming the fixed-window-vs-per-trial-vector shape
disambiguation works).

| Test | Python call | Notes |
|---|---|---|
| `test_train2array_varwin_nan_trigger_matches_matlab` | `train2array_varwin(ts_resp_stream1, trigger1, trial_start1, trial_end1)` | asserts row 2 (0-indexed) of the result is all-NaN |
| `test_ts2array_nan_trigger_matches_matlab` | `ts2array(ts_resp_ts1, trigger1, trial_start1-60, trial_end1+60)` | asserts `n_resp[2]` is NaN |
| `test_compute_rate_stream_nan_trigger_matches_matlab` | `compute_rate("stream", ts_resp_stream1, trigger1, trial_start1, trial_end1)` | asserts row 2 all-NaN |
| `test_compute_rate_timestamp_nan_trigger_matches_matlab` | `compute_rate("timestamp", ts_resp_ts1, trigger1, trial_start1, trial_end1, win_len=60)` | asserts row 2 all-NaN |
| `test_compute_avggrp_nan_grp_matches_matlab` | `compute_avggrp(x_stream1, rate_stream1, grp1)` | asserts `psth.grpid[2]` is NaN |
| `test_compute_rate_base_sub_win_fixed_window_matches_matlab` | `compute_rate("stream", ..., base_sub_win=np.array([-0.25, -0.1]))` | the `[lo, hi]`-window form |
| `test_compute_rate_base_sub_win_per_trial_matches_matlab` | `compute_rate("stream", ..., base_sub_win=per_trial_base)` | the direct per-trial-vector form |
| `test_compute_rate_stream_lineplot_matches_matlab` | `compute_rate("stream_lineplot", ts_resp_stream1, trigger1, trial_start1, trial_end1)` | `x` scaled by 1/30000 instead of 1/1000 |
| `test_compute_rate_timestamp_short_window_no_smoothing_matches_matlab` | `compute_rate("timestamp", ts_resp_ts1, trigger_clean, -50, 50, win_len=60)` | `trial_end-trial_start <= 200` skips smoothing entirely; also asserts `rate_rsp == array_rsp * 1000` |

## Batch: `plot_timecourse.py` helper functions, `rng(2)`

Exact MATLAB script (`tests/fixtures/ref_helper_rate.mat`,
`ref_helper_plotrange.mat`, `ref_helper_events.mat`):

```matlab
rng(2);
nTime = 3000;
stream = randn(1, nTime);
ts = sort(unique(randi([1 nTime], 80, 1)));   % -> ts(1:10) = [101 137 184 188 195 207 264 280 348 387]

% single window (n=1)
onset1 = 500; offset1 = 800;
rate_ts_single     = ts2rate(ts, onset1, offset1);
rate_stream_single = stream2rate(stream, onset1, offset1);

% multiple windows (n=5)
onset5  = [200; 700; 1200; 1800; 2400];
offset5 = [400; 900; 1500; 2100; 2700];
rate_ts_multi     = ts2rate(ts, onset5, offset5);
rate_stream_multi = stream2rate(stream, onset5, offset5);

% NaN window entries
onset_nan  = [200; NaN; 1200];
offset_nan = [400; 900; NaN];
rate_ts_nan     = ts2rate(ts, onset_nan, offset_nan);
rate_stream_nan = stream2rate(stream, onset_nan, offset_nan);

% window exceeding stream bounds (nTime=3000)
onset_oob  = [100; 2990];
offset_oob = [200; 3050];
rate_stream_oob = stream2rate(stream, onset_oob, offset_oob);
```

Observed values (cited exactly, not reconstructed): with `stream(1:8) =
[-0.1242, -2.5415, 0.2772, -0.196, -0.1962, -0.3057, -1.1289, 0.1942]`,
`ts2rate(ts, 500, 800)` → **26.6667** events/s (8 of the 80 spikes in
`ts` fall in `[500, 800)` ms: `8 / 0.3s = 26.6667`), and
`ts2rate(ts, onset5, offset5)` → `[30, 30, 23.3333, 30, 16.6667]`.
`stream2rate(stream, [100;2990], [200;3050])` →
`[-0.0844, NaN]` — the second window's `offset=3050 > nTime=3000`
correctly produces `NaN` rather than an index error, in both MATLAB and
the Python port.

```matlab
% get_plot_range: single-group and multi-group psth built from the same rate data
nTime2 = 4000;
stream2 = randn(1, nTime2);
trigger2 = [500;1200;2000;2800;3400];
grp_single = ones(5,1);
grp_multi  = [1;2;1;2;1];

[x_g, rate_g] = compute_rate('stream', stream2, trigger2, -300, 300);
psth_single = compute_avggrp(x_g, rate_g, grp_single);
[xl_single, yl_single] = get_plot_range(psth_single);
psth_multi = compute_avggrp(x_g, rate_g, grp_multi);
[xl_multi, yl_multi] = get_plot_range(psth_multi);
```

Observed: `xl_single = xl_multi = [-0.3, 0.3]` (both use the full window
since >5% of trials have data throughout), `yl_single = [-1.5907,
1.4324]`, `yl_multi = [-3.0518, 2.2993]` (wider — splitting into 2 groups
of 2-3 trials each increases per-group SEM, widening the suggested range).

```matlab
% compute_events_on_psth: single-event and multi-event columns
trigger3 = [500;1200;2000;2800;3400];
grp3 = [1;2;1;2;1];
d1 = [50;-30;80;20;-10];
d2 = [300;250;280;320;260];
event_single = trigger3 + d1;
event_multi  = [trigger3+d1, trigger3+d2];

[m_single, skip_single] = compute_events_on_psth(event_single, trigger3, grp3, {'EvA'});
[m_multi, skip_multi]   = compute_events_on_psth(event_multi, trigger3, grp3, {'EvA','EvB'});

% degenerate: event identical to trigger for every trial -> should be flagged "skip"
event_zero = trigger3;
[m_zero, skip_zero] = compute_events_on_psth(event_zero, trigger3, grp3, {'EvZero'});
```

Observed: `event_multi = [[550,800];[1170,1450];[2080,2280];[2820,3120];
[3390,3660]]` (ms, absolute), `med_multi = [[0.05, 0.28]; [-0.005,
0.285]]` (seconds, one row per group: group 1 = trials 1/3/5, group 2 =
trials 2/4), `skip_zero = 1` — confirms the all-zero-offset column is
correctly flagged to skip drawing.

| Test | Python call | Input variant |
|---|---|---|
| `test_ts2rate_single_window_matches_matlab` | `ts2rate(ts, onset1, offset1)` | scalar-equivalent (`n=1`) window |
| `test_ts2rate_multi_window_matches_matlab` | `ts2rate(ts, onset5, offset5)` | vector (`n=5`) windows |
| `test_ts2rate_nan_window_matches_matlab` | `ts2rate(ts, onset_nan, offset_nan)` | one window has `NaN` onset, another `NaN` offset |
| `test_stream2rate_single_window_matches_matlab` | `stream2rate(stream, onset1, offset1)` | `n=1` |
| `test_stream2rate_multi_window_matches_matlab` | `stream2rate(stream, onset5, offset5)` | `n=5` |
| `test_stream2rate_nan_window_matches_matlab` | `stream2rate(stream, onset_nan, offset_nan)` | `NaN` windows |
| `test_stream2rate_out_of_bounds_matches_matlab` | `stream2rate(stream, onset_oob, offset_oob)` | window exceeds `len(stream)` |
| `test_conv2rate_matches_matlab` | `conv2rate("timestamp"/"stream", ..., onset, offset)` for both `n=1` and `n=5`, plus `conv2rate("bogus", ...)` raising `ValueError` | dispatch + error path |
| `test_get_plot_range_single_group_matches_matlab` | `get_plot_range(psth)`, 1 group | array shape `[1, nTime]` |
| `test_get_plot_range_multi_group_matches_matlab` | `get_plot_range(psth)`, 2 groups | array shape `[2, nTime]` |
| `test_compute_events_on_psth_single_event_matches_matlab` | `compute_events_on_psth(events, trigger, grp, ["EvA"])` | `events` is `[5]` (1D) |
| `test_compute_events_on_psth_multi_event_matches_matlab` | same, `events` is `[5, 2]` | 2 event columns |
| `test_compute_events_on_psth_skip_flag_matches_matlab` | `events == trigger` for every trial | degenerate all-zero-offset case |

## Batch: large-scale, realistic-magnitude timestamps, `rng(3)`

Every timing input in this codebase (`trigger`/`trial_start`/`trial_end`/
`onset`/`offset`) is documented in the corresponding `.m` file's `help`
text as **milliseconds from session start** — confirmed by reading each
one directly (`help ts2rate`, `help stream2rate`, `help conv2rate`, `help
train2array_varwin`, `help train2array_fixwin`, `help ts2array` via the
MATLAB MCP tool). The batches above all use a synthetic 3-5 second
session, which never exercises timestamps or array indices in the range
real sessions actually produce — the demo's own `sample_session.mat` runs
to `ms_time` values around `2.4e6`. This matters concretely for
`stream2rate.m`, whose help text says it "simply take[s] a subset of data
by using a numeric vector (onset to offset) as array indice for stream" —
i.e. `onset`/`offset` are used **directly as 1-based array indices**, not
just compared against. A bug that only manifests at 5-6 digit indices
would sail straight through a 3-second fixture.

The same help text also flags a second, unrelated edge case worth pinning
down explicitly: `stream2rate` takes `onset <= time <= offset` (inclusive
on **both** ends, not half-open), and says this "is important when window
is small" — so this batch also includes a boundary-inclusivity check with
a 3-sample window and a degenerate 1-sample window (`onset == offset`).

Exact MATLAB script (`tests/fixtures/ref_helper_rate_largescale.mat`) —
a 200,000 ms (200 s) synthetic session, triggers spread across the
10<sup>4</sup>-10<sup>5</sup> ms range:

```matlab
rng(3);
nTime = 200000;
stream_big = randn(1, nTime);
ts_big = sort(unique(randi([1 nTime], 500, 1)));

trigger_big = [30000; 80000; 130000; 170000; 190000];
trial_start = -500; trial_end = 500;
grp_big = [1;2;1;2;1];
win_len = 100;

[arVarwin_big, tVarwin_big] = train2array_varwin(stream_big, trigger_big, trial_start, trial_end);
[arFixwin_big, tFixwin_big] = train2array_fixwin(stream_big, trigger_big, [trial_start trial_end]);
[x_ts2arr_big, arr_ts2arr_big, n_resp_big] = ts2array(ts_big, trigger_big, trial_start-win_len, trial_end+win_len);
[x_stream_big, rate_stream_big, array_stream_big] = compute_rate('stream', stream_big, trigger_big, trial_start, trial_end);
[x_ts_big, rate_ts_big, array_ts_big] = compute_rate('timestamp', ts_big, trigger_big, trial_start, trial_end, 'win_len', win_len);
psth_big = compute_avggrp(x_stream_big, rate_stream_big, grp_big);
[xl_big, yl_big] = get_plot_range(psth_big);

% large realistic single window
onset_big1 = 60000; offset_big1 = 65000;
rate_ts_big_single     = ts2rate(ts_big, onset_big1, offset_big1);
rate_stream_big_single = stream2rate(stream_big, onset_big1, offset_big1);

% large realistic multi-window (5 windows spanning the whole session)
onset_big5  = [10000; 50000; 90000; 140000; 190000];
offset_big5 = [11000; 51600; 92400; 143000; 199000];
rate_ts_big_multi     = ts2rate(ts_big, onset_big5, offset_big5);
rate_stream_big_multi = stream2rate(stream_big, onset_big5, offset_big5);

% large-scale out-of-bounds (second window's offset exceeds nTime by 5000 samples)
onset_big_oob  = [100000; 199995];
offset_big_oob = [100010; 205000];
rate_stream_big_oob = stream2rate(stream_big, onset_big_oob, offset_big_oob);

% compute_events_on_psth with large trigger/event values
d1_big = [5000; -3000; 8000; 2000; -1000];
event_single_big = trigger_big + d1_big;
[m_single_big, skip_single_big] = compute_events_on_psth(event_single_big, trigger_big, grp_big, {'EvA'});

% boundary-inclusivity check: 3-sample window, 1-sample window (onset==offset),
% and a window touching the stream's final sample -- all at 10^5-scale indices
onset_tiny  = [50000; 100000; 199998];
offset_tiny = [50002; 100000; 200000];
rate_stream_tiny = stream2rate(stream_big, onset_tiny, offset_tiny);
expected_tiny = [mean(stream_big(50000:50002)); stream_big(100000); mean(stream_big(199998:200000))];
```

Observed values (cited exactly): `ts2rate(ts_big, 60000, 65000)` →
**2.6** events/s; `stream2rate` on the out-of-bounds pair →
`[0.0697, NaN]` (first window valid, second correctly `NaN` since
`offset=205000 > nTime=200000`); the boundary-inclusivity check —
`rate_stream_tiny = [-0.6175, 1.2989, -0.4294]` — matched
**both** MATLAB's own output *and* an independently, manually computed
`expected_tiny` (`mean(stream(50000:50002))`, `stream(100000)`,
`mean(stream(199998:200000))`) to `atol=1e-12`, so this isn't just
"Python matches MATLAB" but "both match hand-arithmetic."

| Test | Python call | What it's pinning down |
|---|---|---|
| `test_train2array_varwin_large_scale_matches_matlab` | `train2array_varwin(stream_big, trigger_big, -500, 500)` | 10<sup>5</sup>-scale trigger values |
| `test_train2array_fixwin_large_scale_matches_matlab` | `train2array_fixwin(stream_big, trigger_big, (-500, 500))` | same, fixed-window path |
| `test_ts2array_large_scale_matches_matlab` | `ts2array(ts_big, trigger_big, -600, 600)` | 10<sup>5</sup>-scale trigger + spike timestamps |
| `test_compute_rate_stream_large_scale_matches_matlab` | `compute_rate("stream", stream_big, trigger_big, -500, 500)` | full compute_rate at scale |
| `test_compute_rate_timestamp_large_scale_matches_matlab` | `compute_rate("timestamp", ts_big, trigger_big, -500, 500, win_len=100)` | smoothing at scale |
| `test_compute_avggrp_large_scale_matches_matlab` | `compute_avggrp(x_stream_big, rate_stream_big, grp_big)` | group averaging downstream of large-index alignment |
| `test_get_plot_range_large_scale_matches_matlab` | `get_plot_range(psth)` | operates on seconds post-conversion, included for completeness |
| `test_ts2rate_large_scale_matches_matlab` | `ts2rate(ts_big, onset, offset)`, single + 5-window | pure comparison/division, no indexing risk, but scale-tested anyway |
| `test_stream2rate_large_scale_matches_matlab` | `stream2rate(stream_big, onset, offset)`, single + 5-window | **direct 10<sup>5</sup>-scale array indexing** — the main risk this batch targets |
| `test_stream2rate_large_scale_out_of_bounds_matches_matlab` | `stream2rate(stream_big, [100000,199995], [100010,205000])` | out-of-bounds guard at scale; asserts `rate[1]` is NaN |
| `test_stream2rate_tiny_window_boundary_inclusive_matches_matlab` | `stream2rate(stream_big, onset_tiny, offset_tiny)` | inclusive-both-ends semantics + 1-sample window, cross-checked against hand-computed values |
| `test_conv2rate_large_scale_matches_matlab` | `conv2rate("timestamp"/"stream", ..., onset_big1, offset_big1)` | dispatch at scale |
| `test_compute_events_on_psth_large_scale_matches_matlab` | `compute_events_on_psth(event_single_big, trigger_big, grp_big, ["EvA"])` | median-event computation on 10<sup>5</sup>-scale absolute timestamps |

No new bugs surfaced from this batch — every function in this codebase
already worked at float64's full integer precision (exact up to 2<sup>53</sup>,
far beyond any realistic session length in ms), so this batch is best read
as closing a real gap in test *coverage* rather than a bug hunt. It's
still worth keeping: it's the batch that would catch a future regression
like an accidental `int32` cast or an off-by-one that only bites past a
certain magnitude.

## Not MATLAB-parity-tested (validated visually instead)

`image_continuous_array`, `plot_raster_array`, `mark_group_on_plot`,
`plot_events_on_psth`/`plot_events_on_raster`, `shade_plot`, `plot_psma`,
and the `plot_timecourse` orchestrator draw to a matplotlib axis and don't
return a MATLAB-comparable numeric array (MATLAB's equivalents return
graphics-object handles, not values). These were instead validated by
running the same 14 `plot_timecourse` calls through real MATLAB and the
Python port against `sample_session.mat` and comparing the rendered PNGs
side by side (`demo/demo_timecourse_data_analysis.py` + the published
comparison gallery). This is the same split the MD pipeline's plotting
functions (`plot_mxmygrp_tr`, `plot3_tcn`, `plot_psma_md`,
`plot_raster_image`) already use.

## Bugs found through this testing

Two ways bugs surfaced — worth distinguishing because they show why both
kinds of test matter:

**Via `assert_allclose` mismatches (numeric unit tests):**
1. `train2array_fixwin`: MATLAB 1-based → Python 0-based index conversion
   was missing entirely, silently reading the wrong stream sample.
2. `train2array_varwinmd`: complex-valued streams (`'stream_2D'`'s X+iY
   encoding) were silently truncated to their real part by a forced
   `dtype=float` cast.
3. `_conv_same_rows` (used by `compute_rate`'s `'timestamp'` smoothing):
   NumPy's `convolve(..., 'same')` centers an even-length kernel one
   sample differently than MATLAB's `conv2(..., 'same')`. Caught as a
   5.4%-of-elements mismatch, e.g. index `[0, 2]`: Python computed `0.0`,
   MATLAB computed `16.6667`.
4. `train2array_varwinmd`/`ts2array`: used `np.min`/`np.max` for window
   bounds where MATLAB's `min`/`max` silently ignore `NaN` — any `NaN`
   trigger crashed the whole alignment with `ValueError: arange: cannot
   compute length`.
5. `compute_avggrp`'s percentile `estimator`: NumPy's default percentile
   interpolation doesn't match MATLAB's `prctile` (`(i-0.5)/n` vs
   `(i-1)/(n-1)`); fixed via `method="hazen"`.

**Via visual comparison against MATLAB's rendered figures (no numeric
return value to unit-test):**
6. `shade_plot`'s default multi-window colors used
   `linspace(0, 1, n_win)` for HSV hues — hue 0 and hue 1 are both red, so
   two shaded windows rendered as the same color instead of two distinct
   ones.
7. The `'timestamp'` raster was missing MATLAB's `skip_nan=True` flag,
   leaving blank rows and an inflated y-axis for NaN-triggered trials.
8. `image_continuous_array` used matplotlib's `viridis` colormap where
   MATLAB's `imagesc` defaults to `parula` — fixed by pulling the exact
   256-color `parula(256)` LUT from MATLAB (`libtimeseries/parula_colormap.csv`).

## Summary

```
$ .venv\Scripts\python.exe -m pytest -q
52 passed, 2 warnings in ~1.6s
```

| Fixture batch | Files | Tests |
|---|---|---|
| MD pipeline (pre-existing) | `synthetic_input.mat` + 5 refs | 5 |
| Non-MD compute, `rng(0)` | `synthetic_input_nonmd.mat` + 2 refs | 11 |
| Edge cases, `rng(1)` | `ref_nonmd_edge.mat` | 8 |
| `plot_timecourse.py` helpers, `rng(2)` | 3 `ref_helper_*.mat` | 13 |
| Large-scale (10<sup>5</sup> ms), `rng(3)` | `ref_helper_rate_largescale.mat` | 13 |
| Non-MATLAB (pure Python, edge-case reasoning) | — | 1 (`test_compute_avggrp_single_valid_sample_std_is_zero`) |
| Plotting functions | — | 0 (validated visually, see `demo/`) |

The 2 warnings are benign `RuntimeWarning`s from computing statistics over
all-NaN slices in deliberately-NaN-heavy edge-case inputs (the code under
test already handles the NaN correctly; NumPy just warns about the
intermediate step).
