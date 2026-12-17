% Read-only run of demo_analyse_state_space.m, cell by cell; exports every new figure.
OUT = 'C:\Users\user\AppData\Local\Temp\claude\s\712262733223\scratchpad\ssm\figs';
p = genpath('Z:\km_lab\libkm'); parts = strsplit(p, pathsep);
parts = parts(~contains(parts, {'deprecated', '.git', 'private'}) & ~cellfun(@isempty, parts));
addpath(strjoin(parts, pathsep), '-begin');
addpath(genpath('Y:\NeuRLab\paper_code_data\Mante2013\'));
close all; set(0, 'DefaultFigureVisible', 'off');
src = fileread(which('demo_analyse_state_space'));
cells = regexp(src, '(?m)^%%[^\n]*', 'split');
log = {};
for iC = 1:numel(cells)
    before = findobj(0, 'type', 'figure');
    try
        evalin('base', cells{iC}); msg = 'ok';
    catch e
        msg = sprintf('%s @ %s:%d', e.message, e.stack(1).name, e.stack(1).line);
    end
    drawnow; pause(0.5);
    figs = setdiff(findobj(0, 'type', 'figure'), before);
    [~, o] = sort(arrayfun(@(f) f.Number, figs)); figs = figs(o);
    for k = 1:numel(figs)
        exportgraphics(figs(k), fullfile(OUT, sprintf('c%d_%02d_%s.png', iC, k, regexprep(figs(k).Name, '\W+', '_'))));
    end
    log{end+1} = sprintf('cell %d: %d figs, %s', iC, numel(figs), msg);
end
fprintf('%s\n', log{:});
