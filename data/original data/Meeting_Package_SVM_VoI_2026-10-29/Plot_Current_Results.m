%% Plot the current Traditional versus VoI-driven independent-TEST result
clear; clc; close all;

scriptPath = mfilename('fullpath');
projectDir = fileparts(scriptPath);
resultDir = fullfile(projectDir,'VOI_results_SDOF_MC50_IMPROVED');
T = readtable(fullfile(resultDir,'method_level_summary.csv'),'TextType','string');

labels = {'Accuracy-driven','VoI-driven'};
colors = [0.42 0.42 0.42; 0.10 0.45 0.72];
fig = figure('Color','w','Position',[100 100 1350 470]);
tiledlayout(1,3,'TileSpacing','compact','Padding','compact');

ax1 = nexttile;
b = bar(T.TestBalancedAccuracy,0.62,'FaceColor','flat');
b.CData = colors;
xticks(1:2); xticklabels(labels); ylabel('Balanced accuracy');
title('Independent TEST recognition'); grid on;
ylim([0 1]);
add_labels(T.TestBalancedAccuracy,'%.3f');

ax2 = nexttile;
b = bar(T.TestExpectedCost,0.62,'FaceColor','flat');
b.CData = colors;
xticks(1:2); xticklabels(labels); ylabel('Expected decision cost');
title('Lower is better'); grid on;
ylim([0 1.28*max(T.TestExpectedCost)]);
add_labels(T.TestExpectedCost,'%.2f');

ax3 = nexttile;
b = bar(T.TestVoI,0.62,'FaceColor','flat');
b.CData = colors;
xticks(1:2); xticklabels(labels); ylabel('Value of information');
title('Higher is better'); grid on;
ylim([0 1.18*max(T.TestVoI)]);
add_labels(T.TestVoI,'%.2f');

axesList = [ax1 ax2 ax3];
set(axesList,'FontSize',11);
for i = 1:numel(axesList)
    if ~isempty(axesList(i).Toolbar)
        axesList(i).Toolbar.Visible = 'off';
    end
end

exportgraphics(fig,fullfile(projectDir,'CURRENT_RESULT_COMPARISON.png'), ...
    'Resolution',300);
savefig(fig,fullfile(projectDir,'CURRENT_RESULT_COMPARISON.fig'));
fprintf('Saved current comparison figure to: %s\n',projectDir);

function add_labels(values,formatText)
for i = 1:numel(values)
    text(i,values(i),sprintf(formatText,values(i)), ...
        'HorizontalAlignment','center','VerticalAlignment','bottom', ...
        'FontWeight','bold','FontSize',11);
end
end
