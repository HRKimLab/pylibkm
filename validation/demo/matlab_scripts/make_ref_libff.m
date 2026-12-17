% Reference for pylibkm libff port. Read-only use of libkm; writes only the fixture.
OUT = 'Y:\NeuRLab\gitroot\pylibkm\tests\fixtures\ref_libff.mat';
L = load(which('example_photometry_signal.mat'));
oG = preprocess_photometry(L.rawG, L.rawR);
F = struct();
F.idx = 1:1000:size(oG, 2);
F.oG_sub = oG(:, F.idx);
F.oG_mean = mean(oG, 2); F.oG_std = std(oG, 0, 2);
% internals
H = design(fdesign.notch('N,F0,Q',2,60,10,1000));
vG = filter(H, L.rawG); vR = filter(H, L.rawR);
[baseG, fpG] = get_photometry_baseline_simple(vG, 120000, 10, 0);
F.baseG_sub = baseG(F.idx); F.fpG_valid_idx = find(~isnan(fpG)); F.fpG_valid = fpG(F.fpG_valid_idx);
F.vG_sub = vG(F.idx);
F.b = regress(vG', [vR' ones(numel(vR),1) (1:numel(vR))']);
% get_photometry_baseline (needs globals data / gC): synthetic session
rng(7); n = 400000;
raw = 1 + 0.2*sin((1:n)/50000) + 0.05*randn(1, n);
global gC data
gC_old = gC; data_old = data;
gC = struct('VR_FREEMOVE_WO_REW', -999);
data = struct();
data.tr.TrialOn = [20000; 80000; NaN; 150000; 260000];
data.tr.TrialOff = [30000; 95000; NaN; 170000; 300000];
data.tr.UnexpRewOn = [NaN; 120000; NaN; NaN; 200000];
data.one_time_params.Protocol = 1;
data.motor_time = 1:n;
[F.gpb_sm, F.gpb_fp] = get_photometry_baseline(raw, 60000, 10, 0);
F.gpb_raw = raw; F.gpb_on = data.tr.TrialOn; F.gpb_off = data.tr.TrialOff; F.gpb_unexp = data.tr.UnexpRewOn;
gC = gC_old; data = data_old;
save(OUT, '-struct', 'F');
fprintf('saved %s\n', OUT);
