% Reference values for pylibkm round 13 (plot_mpsths options, plotsqscatter 'par').
% Read-only use of libkm; writes only the fixture .mat.
R13 = struct(); OUT = 'Y:\NeuRLab\gitroot\pylibkm\tests\fixtures\ref_round13.mat';
set(0, 'DefaultFigureVisible', 'off'); close all;
S = load(which('GCaMP_TrialOn.mat'));
f = fieldnames(S);

% legend labels (ginfo) + grp_order_only
figure; ax = gca;
avg = plot_mpsths(S, 'ax', ax, 'grp_order_only', 1, 'test_diff', 0);
R13.order_mean = avg.mean; R13.order_sem = avg.sem; R13.order_gname = avg.gname;
R13.legend = get(legend(ax), 'String');

% pct_basediff
figure; ax = gca;
plot_mpsths(S, 'ax', ax, 'pct_basediff', 1, 'test_diff', 0);
axs = findobj(gcf, 'type', 'axes'); ln = findobj(axs(1), 'type', 'line');
R13.pct_y = get(ln(end), 'YData'); R13.pct_x = get(ln(end), 'XData');

% avg_grp on one-group psths
S1 = filter_psth_group(S, logical([1 0 0]'));
R13.avg_grp = [1 1 2 2 1 2 1 2]';
figure; ax = gca;
avg = plot_mpsths(S1, 'ax', ax, 'avg_grp', R13.avg_grp, 'psth_sort_format', 'no_sort', 'test_diff', 0);
R13.avggrp_mean = avg.mean; R13.avggrp_sem = avg.sem; R13.avggrp_gname = avg.gname;

% use_subgrp_psths: the last 3 psths keep groups 1 and 3 only
S2 = S;
for i = 6:8, S2.(f{i}) = filter_psth_group(S.(f{i}), logical([1 0 1]')); end
figure; ax = gca;
avg = plot_mpsths(S2, 'ax', ax, 'use_subgrp_psths', 1, 'check_ginfo', 0, 'test_diff', 0);
R13.subgrp_mean = avg.mean; R13.subgrp_numel = avg.numel; R13.subgrp_gname = avg.gname;
figure; ax = gca;
avg = plot_mpsths(S2, 'ax', ax, 'use_subgrp_psths', 0, 'check_ginfo', 0, 'test_diff', 0);
R13.nosubgrp_mean = avg.mean;

% image plot, sort_by_grp off
figure; ax = gca;
plot_mpsths(S, 'ax', ax, 'plot_type', 'image', 'sort_by_grp', 0, 'test_diff', 0);
im = findobj(ax, 'type', 'image'); R13.img_unsorted = get(im(end), 'CData');
figure; ax = gca;
plot_mpsths(S, 'ax', ax, 'plot_type', 'image', 'sort_by_grp', 1, 'test_diff', 0);
im = findobj(ax, 'type', 'image'); R13.img_sorted = get(im(end), 'CData');

% plotsqscatter 'par' = paired ttest
rng(13); R13.sq_x = randn(25, 1); R13.sq_y = R13.sq_x + 0.3 + randn(25, 1) * 0.5; R13.sq_x([3 9]) = NaN;
[~, R13.sq_p_par] = ttest(R13.sq_x, R13.sq_y);
R13.sq_p_nonpar = signrank(R13.sq_x, R13.sq_y);
R13.psth_names = f;
save(OUT, '-struct', 'R13');
fprintf('saved %s\n', OUT);
