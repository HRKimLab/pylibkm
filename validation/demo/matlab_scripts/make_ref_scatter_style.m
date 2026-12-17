% Reference for plot_scatter's marker/colour/size choices: the gscatter line
% objects real plot_scatter.m draws for several group layouts.
% Read-only use of libkm; writes only the fixture.
OUT = 'Y:\NeuRLab\gitroot\pylibkm\tests\fixtures\ref_scatter_style.mat';
set(0, 'DefaultFigureVisible', 'off'); close all;
global gP
gP_old = gP; gP = [];
rng(21);
C = {};
n = 60;
x = randn(n,1); y = x + randn(n,1)*.5;
C{end+1} = struct('name','one_group', 'x',x, 'y',y, 'grp',zeros(n,1), 'cmap',[]);
x2 = randn(150,1); y2 = x2 + randn(150,1);
C{end+1} = struct('name','one_group_n150', 'x',x2, 'y',y2, 'grp',zeros(150,1), 'cmap',[]);
g3 = randi(3, n, 1) * 2;  % values 2,4,6
C{end+1} = struct('name','three_groups', 'x',x, 'y',y, 'grp',g3, 'cmap',[]);
g5 = randi(5, n, 1) - 3;  % values -2..2
C{end+1} = struct('name','five_groups', 'x',x, 'y',y, 'grp',g5, 'cmap',[]);
g12 = randi(12, 120, 1); x12 = randn(120,1); y12 = x12 + randn(120,1);
C{end+1} = struct('name','twelve_groups', 'x',x12, 'y',y12, 'grp',g12, 'cmap',[]);
g2c = [randi(2, n, 1)*10, randi(3, n, 1)];   % 2 subjects x 3 conditions
C{end+1} = struct('name','two_col_grp', 'x',x, 'y',y, 'grp',g2c, 'cmap',[]);
g2d = [randi(3, n, 1)+100, randi(2, n, 1)-1];  % 3 subjects x 2 conditions, NaN x in some rows
xn = x; xn([3 7 11]) = NaN;
C{end+1} = struct('name','two_col_grp_nan', 'x',xn, 'y',y, 'grp',g2d, 'cmap',[]);
g22 = [randi(2, n, 1)*10, randi(2, n, 1)];   % 2 subjects x 2 conditions: nGrp = 4*2 = 8 < 10
C{end+1} = struct('name','two_by_two', 'x',x, 'y',y, 'grp',g22, 'cmap',[]);
g22l = [9 + 91*(randi(2, n, 1)-1), randi(2, n, 1)+4];   % subjects 9 and 100: text order differs from numeric
C{end+1} = struct('name','two_by_two_lex', 'x',x, 'y',-y, 'grp',g22l, 'cmap',[]);
autumn3 = [1 0 0; 1 .5 0; .9 .8 0];
C{end+1} = struct('name','gp_cmap_three', 'x',x, 'y',y, 'grp',g3, 'cmap',autumn3);
C{end+1} = struct('name','sq_five_groups', 'x',x, 'y',y, 'grp',g5, 'cmap',[]);

for i = 1:numel(C)
    c = C{i};
    gP = []; if ~isempty(c.cmap), gP.cmap = c.cmap; end
    figure;
    if startsWith(c.name, 'sq_')
        [~,~,~,~,~,~,~,hS] = plotsqscatter(c.x, c.y, c.grp);
    else
        [~,~,~,~,~,~,hS] = plot_scatter(c.x, c.y, c.grp);
    end
    ax = gca;
    nh = numel(hS);
    c.marker = cell(nh,1); c.msize = zeros(nh,1); c.color = zeros(nh,3);
    c.mface = cell(nh,1); c.xdata = cell(nh,1); c.dispname = cell(nh,1);
    for k = 1:nh
        c.marker{k} = hS(k).Marker; c.msize(k) = hS(k).MarkerSize; c.color(k,:) = hS(k).Color;
        mf = hS(k).MarkerFaceColor; if ischar(mf), c.mface{k} = mf; else, c.mface{k} = mat2str(mf); end
        c.xdata{k} = hS(k).XData(:); c.dispname{k} = hS(k).DisplayName;
    end
    c.xlim = ax.XLim; c.ylim = ax.YLim;
    hLeg = findobj(gcf, 'type', 'legend');
    if isempty(hLeg), c.legend = {}; else, c.legend = hLeg.String; end
    C{i} = c;
end
gP = gP_old; close all; set(0, 'DefaultFigureVisible', 'on');
cases = C;
save(OUT, 'cases');
