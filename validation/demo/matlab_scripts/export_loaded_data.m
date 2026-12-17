% Export the variables each libkm demo LOADS (before any analysis), so
% validation/demo/data_check/check_loaded_data.py can compare them with what the
% Python demos load. Read-only use of libkm and the data; writes only into
% Y:\NeuRLab\gitroot\pylibkm\validation\demo\data_check\matlab_exports\.
% Needs libkm on the path first (genpath('Z:\km_lab\libkm') with -begin, minus
% deprecated/.git/private), and Y:\NeuRLab\Analysis reachable for the ss part.
OUTDIR = 'Y:\NeuRLab\gitroot\pylibkm\validation\demo\data_check\matlab_exports\';
if ~exist(OUTDIR, 'dir'), mkdir(OUTDIR); end

%% demo_population_analysis_framework.m: lines 31-63, 96-99, 107
clear aPD
L = splitlines(fileread(which('demo_population_analysis_framework')));
eval(strjoin(L(31:58), newline));
evalc('LoadPopulationData5Key;');
E.aPD_load = aPD; E.pcd_colname = pcd_colname;
eval(strjoin(L(96:106), newline));   % pre-filter (all-NaN rows) + bBeh/bNeuron flags
E.aPD_elim = aPD;
evalc(strjoin(L(107), newline));     % transfer_beh_to_neurons;
E.aPD_transfer = aPD;
save([OUTDIR 'matlab_bt.mat'], '-struct', 'E'); clear E

%% demo_timecourse_data_analysis.m
E = struct();
S = load('sample_session.mat', 'ms_time', 'lick','speed','DAsensor','expcond','event', 'position');
for f = {'ms_time','lick','speed','DAsensor','expcond','position'}, E.(['ss_' f{1}]) = S.(f{1}); end
E.ss_event_names = S.event.Properties.VariableNames; E.ss_event = table2array(S.event);
E.gcamp = psths2plain(load('GCaMP_TrialOn.mat'));
[cD, tD] = load_tabular_dataset_info('Y:\NeuRLab\BatchFiles\example_dataset_table2 - sheet1.tsv');
E.tab_cD = cD;
E.dn_VR_LASTDAY = get_datanames(tD, 'VR_LASTDAY');
E.dn_VR_ONE_TP2 = get_datanames(tD, 'VR_ONE_TP2');
E.dn_VR_SPD2 = get_datanames(tD, 'VR_SPD2');
E.loconv = psths2plain(load('Z:\km_lab\libkm\libtimeseries\pop_neuron_LocOnV.mat'));
P = load('probe_recording_sample.mat', 'cSpikes', 'trial_start', 'rew_on');
E.pr_cSpikes = P.cSpikes; E.pr_trial_start = P.trial_start; E.pr_rew_on = P.rew_on;
save([OUTDIR 'matlab_tc.mat'], '-struct', 'E'); clear E

%% demo_analyse_state_space.m lines 3-33 (load + filter of the 4 psth families;
% line 1 adds Mante2013, whose nanstd shadows MATLAB's, so it is skipped)
E = struct();
L = splitlines(fileread(which('demo_analyse_state_space')));
evalc(strjoin(L(3:33), newline));
key = {'mp0_ph0','mp0_ph180','mp2_ph0','mp2_ph180'}; k = 0;
for iMP = 1:2, for iP = 1:2, k = k + 1; E.(key{k}) = psths2plain(cPSTH{iMP, iP}); end; end
P = load('probe_recording_sample.mat', 'cSpikes', 'trial_start', 'rew_on');
E.pr_cSpikes = P.cSpikes; E.pr_trial_start = P.trial_start; E.pr_rew_on = P.rew_on;
save([OUTDIR 'matlab_ss.mat'], '-struct', 'E'); clear E

%% demo_photometry_preprocessing.m
E = load('example_photometry_signal.mat');
save([OUTDIR 'matlab_ff.mat'], '-struct', 'E'); clear E

%% demo_population_analysis_functions.m: the Python demo reads its seeded inputs from this fixture
E = load('Y:\NeuRLab\gitroot\pylibkm\tests\fixtures\ref_population_synthetic_input.mat');
save([OUTDIR 'matlab_pf.mat'], '-struct', 'E'); clear E
disp('export_loaded_data: done');

function out = psths2plain(cP)
% struct of psths -> struct of plain fields (tables flattened)
out = struct(); fn = fieldnames(cP);
out.names__ = fn;
for i = 1:numel(fn)
    p = cP.(fn{i}); q = struct();
    for f = {'x','mean','sem','numel','gname','gnumel'}
        if isfield(p, f{1}), q.(f{1}) = p.(f{1}); end
    end
    if isfield(p, 'event') && istable(p.event)
        q.event = table2array(p.event); q.event_names = p.event.Properties.VariableNames;
    end
    out.(fn{i}) = q;
end
end

