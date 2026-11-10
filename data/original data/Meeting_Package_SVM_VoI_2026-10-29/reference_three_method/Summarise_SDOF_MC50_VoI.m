%% Summarise the fixed-realisation MC50 Baseline/A/B comparison
clear; clc; close all;

scriptPath = mfilename('fullpath');
projectDir = fileparts(scriptPath);
resultDir = fullfile(projectDir,'VOI_results_SDOF_MC50');
fixedThreeActionMode = strcmpi(strtrim(getenv('VOI_FIXED3ACTION')),'1');
costScenario = lower(string(strtrim(getenv('VOI_COST_SCENARIO'))));
if strlength(costScenario)==0
    costScenario = "nominal";
end
if fixedThreeActionMode
    resultDir = fullfile(projectDir,'VOI_results_SDOF_MC50_FIXED3ACTION');
elseif costScenario=="high_consequence"
    resultDir = fullfile(projectDir,'VOI_results_SDOF_MC50_COST_HIGHCONSEQ');
elseif costScenario=="minor_false_x2"
    resultDir = fullfile(projectDir,'VOI_results_SDOF_MC50_COST_MINOR_FALSE_X2');
elseif costScenario~="nominal"
    error('Unknown VOI_COST_SCENARIO: %s',costScenario);
end

decisionParameters = load(fullfile(resultDir,'selected_candidates.mat'), ...
    'pi_real','C_action');
noInformationCost = min(decisionParameters.C_action*decisionParameters.pi_real(:));

base = readtable(fullfile(resultDir,'results_baseline_corrected.csv'),'TextType','string');
A = readtable(fullfile(resultDir,'results_approachA_corrected.csv'),'TextType','string');
B = readtable(fullfile(resultDir,'results_approachB_corrected.csv'),'TextType','string');

% Each method must be selected without looking at TEST. Baseline uses its
% declared validation balanced-accuracy objective; A and B use validation
% VoI. TEST is reported only after those three selections are fixed.
[~,iBase] = max(base.ValBalAcc);
[~,iA] = max(A.ValVoI);
[~,iB] = max(B.ValVoI);
selected = [base(iBase,:); A(iA,:); B(iB,:)];

methodSummary = table;
methodSummary.Method = selected.Method;
methodSummary.SelectedModel = selected.Model;
methodSummary.Hyperparams = selected.Hyperparams;
methodSummary.wMD = selected.wMD;
methodSummary.wSD = selected.wSD;
methodSummary.ValBalAcc = selected.ValBalAcc;
methodSummary.ValVoI = selected.ValVoI;
methodSummary.TestBalAcc = selected.TestBalAcc;
methodSummary.TestVoI = selected.TestVoIFixed;
methodSummary.TestExpectedCost = selected.TestExpectedCostFixed;
methodSummary.TestMDMiss = selected.TestMDMiss;
methodSummary.TestSDMiss = selected.TestSDMiss;
methodSummary.DecisionMap = selected.DecisionMap;

baseVoI = methodSummary.TestVoI(1);
baseCost = methodSummary.TestExpectedCost(1);
methodSummary.DeltaVoIVsBaseline = methodSummary.TestVoI-baseVoI;
if baseVoI>0
    methodSummary.VoIGainPercentVsBaseline = ...
        100*methodSummary.DeltaVoIVsBaseline/baseVoI;
else
    % A percentage increase relative to a negative VoI is not meaningful.
    methodSummary.VoIGainPercentVsBaseline = nan(height(methodSummary),1);
end
methodSummary.CostReductionVsBaseline = ...
    baseCost-methodSummary.TestExpectedCost;
methodSummary.CostReductionPercentVsBaseline = ...
    100*methodSummary.CostReductionVsBaseline/baseCost;

families = ["Linear";"Poly2";"RBF"];
familySummary = table('Size',[numel(families) 9], ...
    'VariableTypes',{'string','double','double','double','double', ...
    'double','double','double','double'}, ...
    'VariableNames',{'Model','BaselineTestVoI','ApproachATestVoI', ...
    'ApproachBTestVoI','DeltaA_vsBaseline','DeltaB_vsBaseline', ...
    'DeltaB_vsA','GainA_Percent','GainB_Percent'});
for i = 1:numel(families)
    model = families(i);
    vb = base.TestVoIFixed(base.Model==model);
    va = A.TestVoIFixed(A.Model==model);
    vB = B.TestVoIFixed(B.Model==model);
    familySummary(i,:) = {model,vb,va,vB,va-vb,vB-vb,vB-va, ...
        positive_base_gain_percent(va,vb),positive_base_gain_percent(vB,vb)};
end

writetable(methodSummary,fullfile(resultDir,'method_level_summary.csv'));
writetable(familySummary,fullfile(resultDir,'family_level_voi_differences.csv'));

fig = figure('Color','w','Position',[100 100 1100 520]);
tiledlayout(1,2,'Padding','loose','TileSpacing','compact');

ax1 = nexttile;
b1 = bar(1:3,methodSummary.TestVoI,0.65);
b1.FaceColor = 'flat';
b1.CData = [0.45 0.45 0.45; 0.13 0.47 0.71; 0.90 0.45 0.10];
xticks(1:3);
xticklabels({'Baseline','Approach A','Approach B'});
if fixedThreeActionMode
    ylabel(sprintf('Net policy value (%.0f - expected cost)',noInformationCost));
    title('Independent-test value of prescribed policy','FontSize',14);
else
    ylabel(sprintf('VoI (%.0f - expected cost)',noInformationCost));
    title('Independent-test VoI (Bayesian decision policy)', ...
        'FontSize',14);
end
grid on;
yMin = min(methodSummary.TestVoI);
yMax = max(methodSummary.TestVoI);
pad = 0.12*max(max(abs([yMin yMax])),1);
ylim([min(0,yMin-pad) max(0,yMax+pad)]);
yline(0,'k-','LineWidth',1);
for i = 1:height(methodSummary)
    text(i,methodSummary.TestVoI(i),sprintf('%.2f',methodSummary.TestVoI(i)), ...
        'HorizontalAlignment','center','VerticalAlignment','bottom','FontSize',11);
end

ax2 = nexttile;
b2 = bar(1:3,methodSummary.TestExpectedCost,0.65);
b2.FaceColor = 'flat';
b2.CData = b1.CData;
xticks(1:3);
xticklabels({'Baseline','Approach A','Approach B'});
ylabel('Expected decision cost');
title(sprintf('Expected decision cost (no-information = %.0f)', ...
    noInformationCost),'FontSize',14);
grid on;
ylim([0 1.18*max(methodSummary.TestExpectedCost)]);
for i = 1:height(methodSummary)
    text(i,methodSummary.TestExpectedCost(i), ...
        sprintf('%.2f',methodSummary.TestExpectedCost(i)), ...
        'HorizontalAlignment','center','VerticalAlignment','bottom','FontSize',11);
end

set(findall(fig,'Type','axes'),'FontSize',11);
if ~isempty(ax1.Toolbar)
    ax1.Toolbar.Visible = 'off';
end
if ~isempty(ax2.Toolbar)
    ax2.Toolbar.Visible = 'off';
end

exportgraphics(fig,fullfile(resultDir,'MC50_method_level_VoI_and_cost.png'), ...
    'Resolution',300);
savefig(fig,fullfile(resultDir,'MC50_method_level_VoI_and_cost.fig'));

disp('================ METHOD-LEVEL SUMMARY ================');
disp(methodSummary);
disp('================ FAMILY-LEVEL DIFFERENCES =============');
disp(familySummary);
fprintf('Summary outputs saved to:\n%s\n',resultDir);

function p = positive_base_gain_percent(value,base)
if base>0
    p=100*(value-base)/base;
else
    p=NaN;
end
end
