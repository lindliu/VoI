%% Build an improved three-state SVM candidate bank for the VoI demonstration.
% Ground-truth states are instantaneous stiffness-loss bands:
%   ND: loss < 2%, MD: 2% <= loss < 15%, SD: loss >= 15%.
% The model uses measured-response features only. Stiffness is used solely
% to create simulation labels and is never included in X.

clear; clc; rng(42);
scriptPath = mfilename('fullpath');
projectDir = fileparts(scriptPath);
dataFile = fullfile(projectDir,'SDOF_MC50','SDOF_MC50_features.csv');
outDir = fullfile(projectDir,'VOI_results_SDOF_MC50_IMPROVED');
if ~isfolder(outDir), mkdir(outDir); end

T = readtable(dataFile);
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
stateNames = ["ND","MD","SD"];
actionNames = ["none","minor","major"];

relativeBandwidth = T.spectral_bandwidth./max(T.spectral_centroid,eps);
X = [log(max(T.f_peak,eps)), T.f_selected, T.e_high, ...
    T.spectral_centroid, relativeBandwidth, log(max(T.a_peak,eps))];
featureNames = ["log_f_peak","f_selected","e_high", ...
    "spectral_centroid","relative_bandwidth","log_a_peak"];

split = upper(string(T.split));
idxTrain = split=="TRAIN";
idxValidation = split=="VALIDATION";
idxTest = split=="TEST";
Xtrain = X(idxTrain,:); ytrain = y(idxTrain);
Xvalidation = X(idxValidation,:); yvalidation = y(idxValidation);
Xdev = X(idxTrain|idxValidation,:); ydev = y(idxTrain|idxValidation);
Xtest = X(idxTest,:); ytest = y(idxTest);

piReal = [0.995 0.004 0.001];
costMatrix = [0 1e4 4e5; 2e3 5e3 1e5; 8e3 1.5e4 2e4];
laplaceAlpha = 0.5;

families = ["Linear","Poly2","RBF"];
wMDGrid = [1 2 4 6];
wSDGrid = [1 2 4 8];
nCandidates = numel(families)*numel(wMDGrid)*numel(wSDGrid);
familyIndex = zeros(nCandidates,1);
wMD = zeros(nCandidates,1);
wSD = zeros(nCandidates,1);
row = 0;
for f = 1:numel(families)
    for i = 1:numel(wMDGrid)
        for j = 1:numel(wSDGrid)
            row = row+1;
            familyIndex(row) = f;
            wMD(row) = wMDGrid(i);
            wSD(row) = wSDGrid(j);
        end
    end
end

Mvalidation = cell(nCandidates,1);
validationBA = nan(nCandidates,1);
validationCost = nan(nCandidates,1);
validationVoI = nan(nCandidates,1);
decisionMap = cell(nCandidates,1);

parallelActive = false;
if license('test','Distrib_Computing_Toolbox')
    pool = gcp('nocreate');
    if isempty(pool), pool = parpool('Processes'); end
    parallelActive = ~isempty(pool);
end
fprintf('Building %d candidates | parallel=%d\n',nCandidates,parallelActive);

if parallelActive
    parfor candidateId = 1:nCandidates
        family = families(familyIndex(candidateId));
        M = fit_validation_confusion(Xtrain,ytrain,Xvalidation,yvalidation, ...
            family,wMD(candidateId),wSD(candidateId));
        [cost,voi,map] = decision_metrics(M,piReal,costMatrix,laplaceAlpha);
        Mvalidation{candidateId} = M;
        validationBA(candidateId) = balanced_accuracy(M);
        validationCost(candidateId) = cost;
        validationVoI(candidateId) = voi;
        decisionMap{candidateId} = map;
    end
else
    for candidateId = 1:nCandidates
        family = families(familyIndex(candidateId));
        M = fit_validation_confusion(Xtrain,ytrain,Xvalidation,yvalidation, ...
            family,wMD(candidateId),wSD(candidateId));
        [cost,voi,map] = decision_metrics(M,piReal,costMatrix,laplaceAlpha);
        Mvalidation{candidateId} = M;
        validationBA(candidateId) = balanced_accuracy(M);
        validationCost(candidateId) = cost;
        validationVoI(candidateId) = voi;
        decisionMap{candidateId} = map;
    end
end

[~,traditionalId] = max(validationBA);
[~,voiId] = min(validationCost);
MtestTraditional = fit_test_confusion(Xdev,ydev,Xtest,ytest, ...
    families(familyIndex(traditionalId)),wMD(traditionalId),wSD(traditionalId));
if voiId==traditionalId
    MtestVoi = MtestTraditional;
else
    MtestVoi = fit_test_confusion(Xdev,ydev,Xtest,ytest, ...
        families(familyIndex(voiId)),wMD(voiId),wSD(voiId));
end

mapTraditional = decisionMap{traditionalId};
mapVoi = decisionMap{voiId};
testBATraditional = balanced_accuracy(MtestTraditional);
testBAVoi = balanced_accuracy(MtestVoi);
testCostTraditional = expected_cost(normalize_confusion(MtestTraditional,laplaceAlpha), ...
    piReal,costMatrix,mapTraditional);
testCostVoi = expected_cost(normalize_confusion(MtestVoi,laplaceAlpha), ...
    piReal,costMatrix,mapVoi);
noInfoCost = min(costMatrix*piReal');

candidateId = (1:nCandidates)';
family = reshape(families(familyIndex),[],1);
hyperparameters = strings(nCandidates,1);
mapString = strings(nCandidates,1);
for i = 1:nCandidates
    hyperparameters(i) = hp_string(family(i));
    mapString(i) = sprintf('predND->%s | predMD->%s | predSD->%s', ...
        actionNames(decisionMap{i}(1)+1),actionNames(decisionMap{i}(2)+1), ...
        actionNames(decisionMap{i}(3)+1));
end
summary = table(candidateId,family,hyperparameters,wMD,wSD, ...
    validationBA,validationCost,validationVoI,mapString, ...
    'VariableNames',{'CandidateID','Family','Hyperparameters','wMD','wSD', ...
    'ValBalancedAccuracy','ValExpectedCost','ValVoI','DecisionMap'});
writetable(summary,fullfile(outDir,'candidate_bank_summary.csv'));

bank = repmat(struct('id',0,'family','','hyperparameters','','wMD',0,'wSD',0, ...
    'val',[],'balAcc',0,'nominalValCost',0,'nominalValVoI',0),nCandidates,1);
for i = 1:nCandidates
    bank(i).id = i;
    bank(i).family = char(family(i));
    bank(i).hyperparameters = char(hyperparameters(i));
    bank(i).wMD = wMD(i);
    bank(i).wSD = wSD(i);
    bank(i).val = Mvalidation{i};
    bank(i).balAcc = validationBA(i);
    bank(i).nominalValCost = validationCost(i);
    bank(i).nominalValVoI = validationVoI(i);
end
fid = fopen(fullfile(outDir,'candidate_bank_validation.json'),'w');
assert(fid>=0,'Could not create candidate-bank JSON.');
cleanup = onCleanup(@()fclose(fid));
fprintf(fid,'%s',jsonencode(bank,'PrettyPrint',true));
clear cleanup

write_confusion_csv(Mvalidation{traditionalId}, ...
    fullfile(outDir,'Mval_Traditional_Selected.csv'));
write_confusion_csv(MtestTraditional, ...
    fullfile(outDir,'Mtest_Traditional_Selected.csv'));
write_confusion_csv(Mvalidation{voiId}, ...
    fullfile(outDir,'Mval_VoI_Selected.csv'));
write_confusion_csv(MtestVoi, ...
    fullfile(outDir,'Mtest_VoI_Selected.csv'));

method = ["Traditional";"VoI"];
selectedCandidate = [traditionalId;voiId];
selectedFamily = [family(traditionalId);family(voiId)];
selectedWMD = [wMD(traditionalId);wMD(voiId)];
selectedWSD = [wSD(traditionalId);wSD(voiId)];
valBA = [validationBA(traditionalId);validationBA(voiId)];
valCost = [validationCost(traditionalId);validationCost(voiId)];
valVoI = [validationVoI(traditionalId);validationVoI(voiId)];
testBA = [testBATraditional;testBAVoi];
testCost = [testCostTraditional;testCostVoi];
testVoI = noInfoCost-testCost;
methodSummary = table(method,selectedCandidate,selectedFamily,selectedWMD,selectedWSD, ...
    valBA,valCost,valVoI,testBA,testCost,testVoI, ...
    'VariableNames',{'Method','CandidateID','Family','wMD','wSD','ValBalancedAccuracy', ...
    'ValExpectedCost','ValVoI','TestBalancedAccuracy','TestExpectedCost','TestVoI'});
writetable(methodSummary,fullfile(outDir,'method_level_summary.csv'));

configuration = struct('FeatureNames',featureNames,'NDThreshold',ndThreshold, ...
    'SDThreshold',sdThreshold,'Prior',piReal,'CostMatrix',costMatrix, ...
    'CandidateCount',nCandidates,'TraditionalCandidateID',traditionalId, ...
    'VoICandidateID',voiId);
fid = fopen(fullfile(outDir,'feature_configuration.json'),'w');
assert(fid>=0,'Could not create feature-configuration JSON.');
cleanup = onCleanup(@()fclose(fid));
fprintf(fid,'%s',jsonencode(configuration,'PrettyPrint',true));
clear cleanup
save(fullfile(outDir,'improved_candidate_bank.mat'),'bank','summary','methodSummary', ...
    'configuration','MtestTraditional','MtestVoi','-v7.3');

fprintf('\nTraditional selected: ID %d | %s | wMD %.1f | wSD %.1f | Val BA %.4f | Test BA %.4f\n', ...
    traditionalId,family(traditionalId),wMD(traditionalId),wSD(traditionalId), ...
    validationBA(traditionalId),testBATraditional);
fprintf('VoI selected: ID %d | %s | wMD %.1f | wSD %.1f | Val cost %.4f | Test cost %.4f\n', ...
    voiId,family(voiId),wMD(voiId),wSD(voiId),validationCost(voiId),testCostVoi);
fprintf('Output: %s\n',outDir);

function M = fit_validation_confusion(Xtrain,ytrain,Xvalidation,yvalidation,family,wMD,wSD)
[model,mu,sigma] = train_model(Xtrain,ytrain,family,wMD,wSD);
prediction = predict(model,(Xvalidation-mu)./sigma);
M = confusionmat(yvalidation,prediction,'Order',[0 1 2]);
end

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

function text = hp_string(family)
switch string(family)
    case "Linear", text = "Kernel=linear, C=3";
    case "Poly2", text = "Kernel=poly2, C=1, KS=1";
    case "RBF", text = "Kernel=rbf, C=1, KS=1";
end
end

function write_confusion_csv(M,filePath)
trueState = ["True_ND";"True_MD";"True_SD"];
Tout = table(trueState,M(:,1),M(:,2),M(:,3), ...
    'VariableNames',{'TrueState','Pred_ND','Pred_MD','Pred_SD'});
writetable(Tout,filePath);
end
