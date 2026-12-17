% Continue demo_analyse_state_space.m after the statement that stops cell 2.
% Path tweaks only (no .m edits): NeuronClusteringTools at the end (kmeansinit),
% and Mante2013 nansuite removed before the synthetic cell (the script itself
% removes it only in its last cell).
OUT = 'C:\Users\user\AppData\Local\Temp\claude\s\712262733223\scratchpad\ssm\figs';
addpath('Z:\km_lab\km_export\UchidaLab\NeuronClusteringTools', '-end');
steps = {
 'b_orig', 'analyze_state_space_orig( TCN_MP0, ''neuron_label'', cMP0, ''grp_label'', dt.m15s100r1e1u1.ginfo.unq_grp_label, ''animation'', 1);'
 'c_comb', ['ss_MP = [ss_MP0; ss_MP180]; TCN_MP = [TCN_MP0 TCN_MP180]; cMP = [cMP0(:); cMP180(:)]; ' ...
            'cCond = [dt.m15s100r1e1u1.ginfo.unq_grp_label(:); dt.m15s100r1e1u1.ginfo.unq_grp_label(:)]; ' ...
            'res = analyze_state_space( TCN_MP, ''neuron_label'', cMP, ''grp_label'', cCond, ''animation'', 1, ''traj_cmap'', [cool(10); copper(10)]);']
 'd_tnc', ['TNC_MP = permute(TCN_MP, [1 3 2]); TNC_MP0 = permute(TCN_MP0, [1 3 2]); ' ...
           'res_TNC = analyze_state_space_TNC( TNC_MP, ''neuron_label'', cMP, ''cond_label'', cCond, ''animation'', 1, ''traj_cmap'', [cool(10); copper(10)]);']
 'e_dimred', ['pc_scores=[]; for iC = 1:size(TNC_MP0, 3), pc_scores(:,:,iC) = TNC_MP0(:,:,iC) * res.pca.coef; end; ' ...
              'pc_scores = permute(pc_scores, [1 3 2]); figure; plot3_TCN(pc_scores(:,:,1:3)); view(2)']
 'f_synth', ['rmpath(''Y:\NeuRLab\paper_code_data\Mante2013\nansuite''); rng(0); sampling_rate = 100; nNeuron = 200; iNeuron = 1:nNeuron; ' ...
             'tick_Time = 0:1/(sampling_rate):1000; off_neuron = linspace(0, 5, nNeuron); ' ...
             'ss_rsp = 2 * sin(pi*tick_Time'' + off_neuron); ss_rsp(:, iNeuron > 100) = cos(2*pi*tick_Time'' + off_neuron(iNeuron > 100)); ' ...
             'ss_rsp = ss_rsp + randn(size(ss_rsp)) * 0.01; setfig(2,1); gna; imagesc(ss_rsp); gna; ' ...
             'trig = find(mod(tick_Time, 2)'' == 0) * 10; plot_timecourseMD(''stream'', ss_rsp, trig(1:100), -200, 1500, [], ''sampling_rate'', 100);']
 'g_probe', ['d = load(''probe_recording_sample.mat'', ''cSpikes'', ''trial_start'', ''rew_on''); ' ...
             '[ax avg_psths pop_psths] = plot_neuron_psths(''timestamp'', d.cSpikes , d.trial_start, -2000, 10000, [], ''n_row'',2,''n_col'', 3,''event'', d.rew_on,''event_header'',''RewOn''); ' ...
             'rng(0); cluster_psths(avg_psths.rate_rsp, ''test_diff'', 0); [ss_rsp rspTCN cF] = psth2ss(pop_psths);']
};
close all; set(0, 'DefaultFigureVisible', 'off');
for i = 1:size(steps, 1)
    before = findobj(0, 'type', 'figure');
    try, evalin('base', steps{i,2}); msg = 'ok';
    catch e, msg = sprintf('%s @ %s:%d', e.message, e.stack(1).name, e.stack(1).line); end
    drawnow; pause(0.5);
    figs = setdiff(findobj(0, 'type', 'figure'), before);
    [~, o] = sort(arrayfun(@(f) f.Number, figs)); figs = figs(o);
    for k = 1:numel(figs)
        exportgraphics(figs(k), fullfile(OUT, sprintf('%s_%02d_%s.png', steps{i,1}, k, regexprep(figs(k).Name, '\W+', '_'))));
    end
    fprintf('%s: %d figs, %s\n', steps{i,1}, numel(figs), msg);
end
