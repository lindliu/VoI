%% Finalise the improved candidate bank after validation models are cached.
clear; clc; rng(42);
scriptPath = mfilename('fullpath');
projectDir = fileparts(scriptPath);
outDir = fullfile(projectDir,'VOI_results_SDOF_MC50_IMPROVED');
summary = readtable(fullfile(outDir,'candidate_bank_summary.csv'),'TextType','string');
bank = jsondecode(fileread(fullfile(outDir,'candidate_bank_validation.json')));

T = readtable(fullfile(projectDir,'SDOF_MC50','SDOF_MC50_features.csv'));
sourceLabel = string(T.label);
Tnd = T(sourceLabel=="ND",{'time_index','k_value'});
[found,loc] = ismember(T.time_index,Tnd.time_index);
assert(all(found),'Every row must have a paired ND reference group.');
stiffnessLoss = 1-T.k_value./Tnd.k_value(loc);
ndThreshold = 0.02;
sdThreshold = 0.15;
y = zeros(height(T),1);
y(stiffnessLoss>=ndThreshold) = 1;
y(stiffnessLoss>=sdThreshold) = 2;

relativeBandwidth = T.spectral_bandwidth./max(T.spectral_centroid,eps);
X = [log(max(T.f_peak,eps)), T.f_selected, T.e_high, ...
    T.spectral_centroid, relativeBandwidth, log(max(T.a_peak,eps))];
featureNames = ["log_f_peak","f_selected","e_high", ...
    "spectral_centroid","relative_bandwidth","log_a_peak"];
split = upper(string(T.split));
idxDev = split=="TRAIN"|split=="VALIDATION";
idxTest = split=="TEST";

[~,traditionalId] = max(summary.ValBalancedAccuracy);
[~,voiId] = min(summary.ValExpectedCost);
MvalidationTraditional = bank(traditionalId).val;
MvalidationVoi = bank(voiId).val;

MtestTraditional = fit_test_confusion(X(idxDev,:),y(idxDev),X(idxTest,:),y(idxTest), ...
    summary.Family(traditionalId),summary.wMD(traditionalId),summary.wSD(traditionalId));
if voiId==traditionalId
    MtestVoi = MtestTraditional;
else
    MtestVoi = fit_test_confusion(X(idxDev,:),y(idxDev),X(idxTest,:),y(idxTest), ...
        summary.Family(voiId),summary.wMD(voiId),summary.wSD(voiId));
end

piReal = [0.995 0.004 0.001];
costMatrix = [0 1e4 4e5; 2e3 5e3 1e5; 8e3 1.5e4 2e4];
laplaceAlpha = 0.5;
[valCostTraditional,valVoITraditional,mapTraditional] = ...
    decision_metrics(MvalidationTraditional,piReal,costMatrix,laplaceAlpha);
[valCostVoi,valVoIVoi,mapVoi] = ...
    decision_metrics(MvalidationVoi,piReal,costMatrix,laplaceAlpha);
testBATraditional = balanced_accuracy(MtestTraditional);
testBAVoi = balanced_accuracy(MtestVoi);
testCostTraditional = expected_cost(normalize_confusion(MtestTraditional,laplaceAlpha), ...
    piReal,costMatrix,mapTraditional);
testCostVoi = expected_cost(normalize_confusion(MtestVoi,laplaceAlpha), ...
    piReal,costMatrix,mapVoi);
noInfoCost = min(costMatrix*piReal');

write_confusion_csv(MvalidationTraditional,fullfile(outDir,'Mval_Traditional_Selected.csv'));
write_confusion_csv(MtestTraditional,fullfile(outDir,'Mtest_Traditional_Selected.csv'));
write_confusion_csv(MvalidationVoi,fullfile(outDir,'Mval_VoI_Selected.csv'));
write_confusion_csv(MtestVoi,fullfile(outDir,'Mtest_VoI_Selected.csv'));

method = ["Traditional";"VoI"];
candidateId = [traditionalId;voiId];
family = [summary.Family(traditionalId);summary.Family(voiId)];
wMD = [summary.wMD(traditionalId);summary.wMD(voiId)];
wSD = [summary.wSD(traditionalId);summary.wSD(voiId)];
valBA = [summary.ValBalancedAccuracy(traditionalId);summary.ValBalancedAccuracy(voiId)];
valCost = [valCostTraditional;valCostVoi];
valVoI = [valVoITraditional;valVoIVoi];
testBA = [testBATraditional;testBAVoi];
testCost = [testCostTraditional;testCostVoi];
testVoI = noInfoCost-testCost;
methodSummary = table(method,candidateId,family,wMD,wSD,valBA,valCost,valVoI, ...
    testBA,testCost,testVoI,'VariableNames',{'Method','CandidateID','Family', ...
    'wMD','wSD','ValBalancedAccuracy','ValExpectedCost','ValVoI', ...
    'TestBalancedAccuracy','TestExpectedCost','TestVoI'});
writetable(methodSummary,fullfile(outDir,'method_level_summary.csv'));

configuration = struct('FeatureNames',featureNames,'NDThreshold',ndThreshold, ...
    'SDThreshold',sdThreshold,'Prior',piReal,'CostMatrix',costMatrix, ...
    'CandidateCount',height(summary),'TraditionalCandidateID',traditionalId, ...
    'VoICandidateID',voiId);
fid = fopen(fullfile(outDir,'feature_configuration.json'),'w');
assert(fid>=0,'Could not create feature-configuration JSON.');
cleanup = onCleanup(@()fclose(fid));
fprintf(fid,'%s',jsonencode(configuration,'PrettyPrint',true));
clear cleanup
save(fullfile(outDir,'improved_candidate_bank.mat'),'bank','summary','methodSummary', ...
    'configuration','MtestTraditional','MtestVoi','-v7.3');

disp(methodSummary);
fprintf('Traditional TEST recall ND/MD/SD: %.4f %.4f %.4f\n', ...
    diag(MtestTraditional)'./sum(MtestTraditional,2)');
fprintf('Finalised output: %s\n',outDir);

function M = fit_test_confusion(Xdev,ydev,Xtest,ytest,family,wMD,wSD)
[model,mu,sigma] = train_model(Xdev,ydev,family,wMD,wSD);
prediction = predict(model,(Xtest-mu)./sigma);
M = confusionmat(ytest,prediction,'Order',[0 1 2]);
end

function [model,mu,sigma] = train_model(X,y,family,wMD,wSD)
mu = mean(X,1); sigma = std(X,0,1); sigma(sigma<eps) = 1;
Xz = (X-mu)./sigma;
weights = zeros(size(y));
classMultiplier = [1 wMD wSD];
for c = 0:2
    weights(y==c) = classMultiplier(c+1)*numel(y)/(3*sum(y==c));
end
switch string(family)
    case "Linear"
        learner = templateSVM('KernelFunction','linear','BoxConstraint',3, ...
            'KernelScale','auto','Standardize',false);
    case "Poly2"
        learner = templateSVM('KernelFunction','polynomial','PolynomialOrder',2, ...
            'BoxConstraint',1,'KernelScale',1,'Standardize',false);
    case "RBF"
        learner = templateSVM('KernelFunction','rbf','BoxConstraint',1, ...
            'KernelScale',1,'Standardize',false);
    otherwise
        error('Unknown family: %s',family);
end
model = fitcecoc(Xz,y,'Learners',learner,'Coding','onevsone','Weights',weights);
end

function value = balanced_accuracy(M)
value = mean(diag(M)./sum(M,2));
end

function [cost,voi,map] = decision_metrics(M,prior,C,alpha)
P = normalize_confusion(M,alpha);
map = optimal_action_map(P,prior,C);
cost = expected_cost(P,prior,C,map);
voi = min(C*prior')-cost;
end

function P = normalize_confusion(M,alpha)
P = (M+alpha)./sum(M+alpha,2);
end

function map = optimal_action_map(P,prior,C)
map = zeros(1,3);
for predicted = 1:3
    posterior = prior.*P(:,predicted)';
    posterior = posterior/sum(posterior);
    [~,action] = min(C*posterior');
    map(predicted) = action-1;
end
end

function cost = expected_cost(P,prior,C,map)
cost = 0;
for trueState = 1:3
    for predicted = 1:3
        cost = cost+prior(trueState)*P(trueState,predicted)* ...
            C(map(predicted)+1,trueState);
    end
end
end

function write_confusion_csv(M,filePath)
trueState = ["True_ND";"True_MD";"True_SD"];
Tout = table(trueState,M(:,1),M(:,2),M(:,3), ...
    'VariableNames',{'TrueState','Pred_ND','Pred_MD','Pred_SD'});
writetable(Tout,filePath);
end
