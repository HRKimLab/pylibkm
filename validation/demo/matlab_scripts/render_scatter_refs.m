% Re-render the MATLAB reference figures that contain plot_scatter/plotsqscatter
% (validation/demo/matlab_pf_01..06, matlab_bt_p03/p06/p07) with the global
% gP cleared, as the libkm demos themselves never set gP.cmap. A gP.cmap left
% over from another script (e.g. DARamping's gP.cmap = gP.cs.autumn) otherwise
% recolours every get_cmap call. Read-only use of libkm and the data.
OUTDIR = 'Y:\NeuRLab\gitroot\pylibkm\validation\demo\';
global gP
gP_old = gP; gP = [];
set(0, 'DefaultFigureVisible', 'off'); close all;

% demo_population_analysis_functions.m inputs (seeded copy used by the Python demo)
d = load('Y:\NeuRLab\gitroot\pylibkm\tests\fixtures\ref_population_synthetic_input.mat');
x = d.x; y = d.y; grp = d.grp;
f = figure; plot_scatter(x, y);                                   save_fig(f, [OUTDIR 'matlab_pf_01_scatter.png']);
f = figure; plotsqscatter(x, y);                                  save_fig(f, [OUTDIR 'matlab_pf_02_sqscatter.png']);
f = figure; plotsqscatter(x, y, grp, 'marker_size', 3);           save_fig(f, [OUTDIR 'matlab_pf_03_sqscatter_grp.png']);
f = figure; plotsqscatter(x, y, grp, 'xl', [-2 2], 'marker_size', 3); save_fig(f, [OUTDIR 'matlab_pf_04_sqscatter_xl.png']);
xn = x; xn(1) = NaN;
f = figure; plotsqscatter(xn, y, grp, 'marker_size', 3);          save_fig(f, [OUTDIR 'matlab_pf_05_sqscatter_nan.png']);
f = figure; plotsqscatter(x, y, grp, 'regress_type', 'type1', 'marker_size', 3); save_fig(f, [OUTDIR 'matlab_pf_06_sqscatter_type1.png']);

% demo_population_analysis_framework.m: load aPD as the demo does (lines 31-58, 63, 96-107)
L = splitlines(fileread(which('demo_population_analysis_framework')));
eval(strjoin(L(31:58), newline));
evalc('LoadPopulationData5Key;');
eval(strjoin(L(96:106), newline));
evalc('transfer_beh_to_neurons;');
f = figure; plot_scatter(aPD(:, beh_avgSpd_TI), aPD(:, beh_antLick), aPD(:, 1));
xlabel('Avg. speed (cm/s)'); ylabel('Ant. lick (lick/s)');        save_fig(f, [OUTDIR 'matlab_bt_p03_scatter_speed_lick.png']);
f = figure; plotsqscatter(aPD(bNeuron, fr_Rew2000), aPD(bNeuron, fr_UnexpRew2000));
xlabel('DA, Exp rew (z)'); ylabel('DA, Unexp rew (z)');            save_fig(f, [OUTDIR 'matlab_bt_p06_sqscatter_fr.png']);
f = figure; plot_scatter(aPD(bNeuron, beh_antLick), aPD(bNeuron, fr_UnexpRew2000) - aPD(bNeuron, fr_Rew2000));
xlabel('Ant. lick (lick/s)'); ylabel('DA(z), Unexp rew - Exp rew'); save_fig(f, [OUTDIR 'matlab_bt_p07_scatter_diff.png']);

gP = gP_old; close all; set(0, 'DefaultFigureVisible', 'on');

function save_fig(f, fpath)
drawnow; pause(0.5);
exportgraphics(f, fpath, 'Resolution', 100);
close(f);
end
