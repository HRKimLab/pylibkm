% Reference for libtimeseries/plotm_xsession.py. Read-only use of libkm.
OUT = 'Y:\NeuRLab\gitroot\pylibkm\tests\fixtures\ref_plotm_xsession.mat';
set(0, 'DefaultFigureVisible', 'off'); close all;
rng(17);
F = struct();
F.mX = randn(7, 6, 2) + reshape(0:5, 1, 6, 1) * 0.4;
F.mX(2, 3, 1) = NaN; F.mX(5, 6, 2) = NaN; F.mX(7, 1, 1) = NaN;
figure;
[~, F.nVS, F.pDiff, F.pDiffRef, F.R, F.pR] = plotm_xsession(F.mX);
figure;
[~, F.med_nVS, F.med_pDiff, F.med_pDiffRef, F.med_R, F.med_pR] = plotm_xsession(F.mX, 'estimator', @nanmedian);
% plotm_xsession.m's median branch stores signrank's 2nd output (h, 0/1), not p.
% The intended p-values, for the Python port:
F.med_pDiffRef_p = NaN(2, 6);
for iL = 1:2, for iS = 1:6
    d = F.mX(:,1,iL) - F.mX(:,iS,iL);
    if nnum(d) > 0, F.med_pDiffRef_p(iL, iS) = signrank(d); end
end, end
close all; set(0, 'DefaultFigureVisible', 'on');
save(OUT, '-struct', 'F');
