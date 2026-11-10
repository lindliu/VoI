function outputs = SDOF_MC50_VoI_SENSITIVITY(nBootstrap)
%SDOF_MC50_VOI_SENSITIVITY Paper-oriented sensitivity analysis for MC50.
%
% This analysis deliberately separates three questions:
%   1) Fixed-model decision sensitivity: keep the three models selected by
%      the original validation analysis, vary priors/costs, redetermine the
%      validation decision map, and evaluate that fixed map on TEST.
%   2) Validation reselection sensitivity: rescore the complete cached
%      validation candidate grid for each decision scenario. No TEST data
%      are used in this step and no SVM is retrained.
%   3) Independent-test uncertainty: refit the originally selected models
%      once and cluster-bootstrap the 10 complete TEST realisations. The
%      200 time states within a realisation are never treated as independent.
%
% Usage:
%   SDOF_MC50_VoI_SENSITIVITY
%   out = SDOF_MC50_VoI_SENSITIVITY(5000)
%
% Inputs:
%   nBootstrap  number of TEST-realisation bootstrap replicates (default 2000)

% Outputs are written to VOI_results_SDOF_MC50/sensitivity.

% Requires Statistics and Machine Learning Toolbox.

% See also Step2_DVU_VoI_CORRECTED_MATCHED_GROUPED.

if nargin < 1 || isempty(nBootstrap)
    nBootstrap = 2000;
end
validateattributes(nBootstrap,{'numeric'},{'scalar','integer','>=',200});

rng(20260818,'twister');
scriptPath = mfilename('fullpath');
projectDir = fileparts(scriptPath);
resultDir = fullfile(projectDir,'VOI_results_SDOF_MC50');
fixedThreeActionMode = strcmpi(strtrim(getenv('VOI_FIXED3ACTION')),'1');
cacheDir = resultDir;
fixedDecisionMap = [];
if fixedThreeActionMode
    resultDir = fullfile(projectDir,'VOI_results_SDOF_MC50_FIXED3ACTION');
    fixedDecisionMap = [1 2 3];
end
outDir = fullfile(resultDir,'sensitivity');
dataFile = fullfile(projectDir,'SDOF_MC50','SDOF_MC50_features.csv');
selectedFile = fullfile(resultDir,'selected_candidates.mat');
summaryFile = fullfile(resultDir,'method_level_summary.csv');
if ~isfolder(outDir), mkdir(outDir); end
assert(isfile(dataFile),'MC50 feature table not found: %s',dataFile);
assert(isfile(selectedFile),'Selected-candidate file not found: %s',selectedFile);

alpha = 0.5;
basePrior = [0.995 0.004 0.001];
baseCost = [0 1.0e4 4.0e5; 2.0e3 5.0e3 1.0e5; 8.0e3 1.5e4 2.0e4];
methods = ["Baseline","Approach A","Approach B"];
families = ["Linear","Poly2","RBF"];

fprintf('\n=== MC50 VoI sensitivity analysis ===\n');
fprintf('Loading selected models, candidate caches, and feature data...\n');
S = load(selectedFile);
summaryT = readtable(summaryFile,'TextType','string');
T = readtable(dataFile,'TextType','string');
required = [string(S.featureNames),"label","split","realization_id"];
assert(all(ismember(required,string(T.Properties.VariableNames))), ...
    'The MC50 table is missing required variables.');

featureNames = cellstr(string(S.featureNames));
X = T{:,featureNames};
labels = upper(strtrim(string(T.label)));
assert(all(ismember(labels,["ND","MD","SD"])), ...
    'The MC50 label column contains an unknown class.');
y = nan(height(T),1);
y(labels=="ND") = 0;
y(labels=="MD") = 1;
y(labels=="SD") = 2;
splitLabel = upper(strtrim(string(T.split)));
idxDev = splitLabel=="TRAIN" | splitLabel=="VALIDATION";
idxTest = splitLabel=="TEST";
Xdev = X(idxDev,:); ydev = y(idxDev);
Xtest = X(idxTest,:); ytest = y(idxTest);
testRealisation = T.realization_id(idxTest);
testIDs = unique(testRealisation,'sorted');
assert(numel(testIDs)==10,'Expected 10 TEST realisations, found %d.',numel(testIDs));

% Recover the overall method winners saved by the primary analysis.
selected = cell(1,3);
selectedFamily = strings(1,3);
for j = 1:3
    rr = summaryT.Method==methods(j);
    assert(nnz(rr)==1,'Cannot identify method-level winner for %s.',methods(j));
    selectedFamily(j) = summaryT.SelectedModel(rr);
    fi = find(families==selectedFamily(j),1);
    assert(~isempty(fi),'Unknown selected model family: %s',selectedFamily(j));
    if j==1
        selected{j} = S.selectedBaseline(fi);
    elseif j==2
        selected{j} = S.selectedA(fi);
    else
        selected{j} = S.selectedB(fi);
    end
end

% Refit the selected models once on TRAIN+VALIDATION. Cache row-level TEST
% predictions because all later sensitivity calculations are deterministic
% matrix operations and should rerun in seconds.
predictionCache = fullfile(outDir,'test_predictions_selected_models.mat');
if isfile(predictionCache)
    oldPred = load(predictionCache,'predictionT','Mtest');
    predictionT = oldPred.predictionT;
    assert(height(predictionT)==sum(idxTest) && ...
        isequal(predictionT.RealisationID,testRealisation) && ...
        isequal(predictionT.TrueLabel,ytest), ...
        'Cached TEST predictions do not match the current MC50 table.');
    pred = [predictionT.PredBaseline,predictionT.PredApproachA,predictionT.PredApproachB];
    Mtest = oldPred.Mtest;
    fprintf('Reusing cached row-level TEST predictions.\n');
else
    fprintf('Refitting the three originally selected models once...\n');
    [XdevZ,XtestZ] = standardize_train_apply(Xdev,Xtest);
    pred = zeros(sum(idxTest),3);
    Mtest = zeros(3,3,3);
    for j = 1:3
        W = observation_weights(ydev,1,selected{j}.w1,selected{j}.w2);
        mdl = fitcecoc(XdevZ,ydev,'Learners',make_template(selected{j}.hp), ...
            'ClassNames',[0 1 2],'Coding','onevsone','Weights',W);
        pred(:,j) = predict(mdl,XtestZ);
        Mtest(:,:,j) = confusionmat(ytest,pred(:,j),'Order',[0 1 2]);
    end
    predictionT = table(testRealisation,T.state_index(idxTest),T.source_time_index(idxTest), ...
        ytest,pred(:,1),pred(:,2),pred(:,3), ...
        'VariableNames',{'RealisationID','StateIndex','SourceTimeIndex','TrueLabel', ...
        'PredBaseline','PredApproachA','PredApproachB'});
    writetable(predictionT,fullfile(outDir,'test_predictions_selected_models.csv'));
    save(predictionCache,'predictionT','Mtest','selected','selectedFamily','methods','families','-v7');
end

% Check that the refit reproduces the confusion matrices reported earlier.
for j = 1:3
    oldFile = fullfile(resultDir,sprintf('Mtest_%s_%s.csv', ...
        method_file_token(methods(j)),selectedFamily(j)));
    oldM = read_confusion_csv(oldFile);
    if ~isequal(oldM,Mtest(:,:,j))
        warning('Refitted %s TEST confusion matrix differs from saved result.',methods(j));
    end
end

% Preload validation caches once. They are only rescored, never retrained.
caches = cell(1,3);
for f = 1:3
    tmp = load(fullfile(cacheDir,sprintf('candidate_cache_%s.mat',families(f))), ...
        'candidateCache');
    caches{f} = tmp.candidateCache;
end

%% 1) PRIOR SENSITIVITY
mdValues = [0.001 0.002 0.004 0.008 0.016];
sdValues = [0.00025 0.0005 0.001 0.002 0.004];
nPrior = numel(mdValues)*numel(sdValues);
priorMatrix = zeros(nPrior,3);
priorLabels = strings(nPrior,1);
priorCosts = cell(nPrior,1);
k = 0;
for im = 1:numel(mdValues)
    for is = 1:numel(sdValues)
        k = k+1;
        priorMatrix(k,:) = [1-mdValues(im)-sdValues(is),mdValues(im),sdValues(is)];
        priorLabels(k) = sprintf('pMD=%g_pSD=%g',mdValues(im),sdValues(is));
        priorCosts{k} = baseCost;
    end
end
fprintf('Evaluating %d fixed-model prior scenarios...\n',nPrior);
priorFixed = fixed_model_scan(priorLabels,priorMatrix,priorCosts, ...
    ones(nPrior,1),ones(nPrior,1),methods,selected,Mtest,alpha,fixedDecisionMap);
writetable(priorFixed,fullfile(outDir,'prior_sensitivity_fixed_models.csv'));
priorReselection = validation_reselection_scan(priorLabels,priorMatrix,priorCosts, ...
    ones(nPrior,1),ones(nPrior,1),caches,families,alpha,fixedDecisionMap);
writetable(priorReselection,fullfile(outDir,'prior_sensitivity_validation_reselection.csv'));

%% 2) MISSED-DAMAGE CONSEQUENCE SENSITIVITY
% MD scale multiplies C(none,MD). SD scale multiplies both inadequate
% actions C(none,SD) and C(minor,SD). Adequate-action costs are unchanged.
mdScales = [0.5 0.75 1 1.5 2 4];
sdScales = [0.5 0.75 1 1.5 2 4];
nCost = numel(mdScales)*numel(sdScales);
costPriors = repmat(basePrior,nCost,1);
costLabels = strings(nCost,1);
costMatrices = cell(nCost,1);
costMdScale = zeros(nCost,1);
costSdScale = zeros(nCost,1);
k = 0;
for im = 1:numel(mdScales)
    for is = 1:numel(sdScales)
        k = k+1;
        C = baseCost;
        C(1,2) = mdScales(im)*baseCost(1,2);
        C(1:2,3) = sdScales(is)*baseCost(1:2,3);
        costMatrices{k} = C;
        costMdScale(k) = mdScales(im);
        costSdScale(k) = sdScales(is);
        costLabels(k) = sprintf('MDx%g_SDx%g',mdScales(im),sdScales(is));
    end
end
fprintf('Evaluating %d fixed-model consequence scenarios...\n',nCost);
costFixed = fixed_model_scan(costLabels,costPriors,costMatrices, ...
    costMdScale,costSdScale,methods,selected,Mtest,alpha,fixedDecisionMap);
writetable(costFixed,fullfile(outDir,'consequence_sensitivity_fixed_models.csv'));
costReselection = validation_reselection_scan(costLabels,costPriors,costMatrices, ...
    costMdScale,costSdScale,caches,families,alpha,fixedDecisionMap);
writetable(costReselection,fullfile(outDir,'consequence_sensitivity_validation_reselection.csv'));

%% 3) ONE-AT-A-TIME COST SENSITIVITY
oatItems = ["MD missed consequence","SD under-preparation", ...
    "Minor-action false alarm","Major-action false alarm"];
oatScales = [0.5 0.75 1 1.5 2 4];
nOAT = numel(oatItems)*numel(oatScales);
oatLabels = strings(nOAT,1);
oatItemCol = strings(nOAT,1);
oatScaleCol = zeros(nOAT,1);
oatPriors = repmat(basePrior,nOAT,1);
oatCosts = cell(nOAT,1);
k = 0;
for ii = 1:numel(oatItems)
    for sc = oatScales
        k = k+1;
        C = baseCost;
        switch ii
            case 1, C(1,2) = sc*baseCost(1,2);
            case 2, C(1:2,3) = sc*baseCost(1:2,3);
            case 3, C(2,1) = sc*baseCost(2,1);
            case 4, C(3,1) = sc*baseCost(3,1);
        end
        oatLabels(k) = sprintf('item%d_x%g',ii,sc);
        oatItemCol(k) = oatItems(ii);
        oatScaleCol(k) = sc;
        oatCosts{k} = C;
    end
end
oatFixed = fixed_model_scan(oatLabels,oatPriors,oatCosts, ...
    nan(nOAT,1),nan(nOAT,1),methods,selected,Mtest,alpha,fixedDecisionMap);
oatFixed.PerturbedItem = repelem(oatItemCol,3);
oatFixed.PerturbationScale = repelem(oatScaleCol,3);
writetable(oatFixed,fullfile(outDir,'cost_OAT_sensitivity_fixed_models.csv'));

%% 4) CLUSTER BOOTSTRAP OF THE TEN INDEPENDENT TEST REALISATIONS
fprintf('Cluster bootstrapping %d replicates from 10 complete TEST realisations...\n', ...
    nBootstrap);
[bootstrapSamples,bootstrapCI,perRealisation] = cluster_bootstrap( ...
    ytest,pred,testRealisation,testIDs,methods,selected,basePrior,baseCost,alpha,nBootstrap);
writetable(bootstrapSamples,fullfile(outDir,'test_realisation_bootstrap_samples.csv'));
writetable(bootstrapCI,fullfile(outDir,'test_realisation_bootstrap_CI.csv'));
writetable(perRealisation,fullfile(outDir,'test_VoI_by_realisation.csv'));

%% 5) COMPACT FIGURE AND RUN MANIFEST
plot_sensitivity_overview(priorFixed,costFixed,bootstrapSamples, ...
    mdValues,sdValues,mdScales,sdScales,fullfile(outDir,'MC50_sensitivity_overview.png'), ...
    fixedThreeActionMode);

manifest = table(nBootstrap,numel(testIDs),alpha,basePrior(1),basePrior(2),basePrior(3), ...
    numel(mdValues),numel(sdValues),numel(mdScales),numel(sdScales), ...
    'VariableNames',{'NBootstrap','NTestRealisations','LaplaceAlpha', ...
    'BasePriorND','BasePriorMD','BasePriorSD','NPriorMDValues','NPriorSDValues', ...
    'NMDConsequenceScales','NSDConsequenceScales'});
writetable(manifest,fullfile(outDir,'sensitivity_run_manifest.csv'));

outputs = struct('PriorFixed',priorFixed,'PriorReselection',priorReselection, ...
    'CostFixed',costFixed,'CostReselection',costReselection,'OATFixed',oatFixed, ...
    'BootstrapSamples',bootstrapSamples,'BootstrapCI',bootstrapCI, ...
    'PerRealisation',perRealisation,'OutputDirectory',string(outDir));
save(fullfile(outDir,'MC50_sensitivity_results.mat'),'outputs','-v7.3');

fprintf('\nSensitivity analysis complete. Outputs:\n%s\n',outDir);
disp(bootstrapCI);
end

function T = fixed_model_scan(labels,priors,costs,mdScale,sdScale, ...
    methods,selected,Mtest,alpha,fixedMap)
nScenario = size(priors,1);
n = nScenario*numel(methods);
Scenario = strings(n,1); Method = strings(n,1); DecisionMap = strings(n,1);
ActionPredND = strings(n,1); ActionPredMD = strings(n,1); ActionPredSD = strings(n,1);
PriorND = zeros(n,1); PriorMD = zeros(n,1); PriorSD = zeros(n,1);
MDConsequenceScale = zeros(n,1); SDConsequenceScale = zeros(n,1);
TestVoI = zeros(n,1); TestExpectedCost = zeros(n,1); NoInformationCost = zeros(n,1);
DeltaVoIVsBaseline = zeros(n,1); RelativeVoIGainPercent = zeros(n,1);
row = 0;
for s = 1:nScenario
    localVoI = zeros(1,numel(methods));
    localRows = zeros(1,numel(methods));
    for j = 1:numel(methods)
        Pval = row_normalize(selected{j}.Msum,alpha);
        if isempty(fixedMap)
            [~,~,~,map] = voi_from_confusion(Pval,priors(s,:),costs{s});
        else
            map = fixedMap;
        end
        Ptest = row_normalize(Mtest(:,:,j),alpha);
        [e,eNo,voi] = evaluate_fixed_policy(Ptest,priors(s,:),costs{s},map);
        row = row+1; localRows(j)=row; localVoI(j)=voi;
        Scenario(row)=labels(s); Method(row)=methods(j);
        PriorND(row)=priors(s,1); PriorMD(row)=priors(s,2); PriorSD(row)=priors(s,3);
        MDConsequenceScale(row)=mdScale(s); SDConsequenceScale(row)=sdScale(s);
        TestVoI(row)=voi; TestExpectedCost(row)=e; NoInformationCost(row)=eNo;
        DecisionMap(row)=map_string(map);
        actions = ["None","Minor","Major"];
        ActionPredND(row)=actions(map(1)); ActionPredMD(row)=actions(map(2));
        ActionPredSD(row)=actions(map(3));
    end
    base = localVoI(1);
    for j = 1:numel(methods)
        DeltaVoIVsBaseline(localRows(j)) = localVoI(j)-base;
        RelativeVoIGainPercent(localRows(j)) = 100*(localVoI(j)-base)/max(abs(base),eps);
    end
end
T = table(Scenario,Method,PriorND,PriorMD,PriorSD,MDConsequenceScale, ...
    SDConsequenceScale,TestVoI,TestExpectedCost,NoInformationCost, ...
    DeltaVoIVsBaseline,RelativeVoIGainPercent,DecisionMap, ...
    ActionPredND,ActionPredMD,ActionPredSD);
end

function T = validation_reselection_scan(labels,priors,costs,mdScale,sdScale, ...
    caches,families,alpha,fixedMap)
methods = ["Baseline","Approach A","Approach B"];
nScenario = size(priors,1); n = nScenario*3;
Scenario = strings(n,1); Method = strings(n,1); SelectedFamily = strings(n,1);
Hyperparameters = strings(n,1); DecisionMap = strings(n,1);
PriorND = zeros(n,1); PriorMD = zeros(n,1); PriorSD = zeros(n,1);
MDConsequenceScale = zeros(n,1); SDConsequenceScale = zeros(n,1);
wMD = zeros(n,1); wSD = zeros(n,1); ValBalAcc = zeros(n,1); ValVoI = zeros(n,1);
DeltaVoIVsBaseline = zeros(n,1); row=0;
for s = 1:nScenario
    baseF=cell(1,3); AF=cell(1,3); BF=cell(1,3);
    for f = 1:3
        allIdx = (1:caches{f}.nCandidates)';
        baseF{f} = choose_cached(caches{f},allIdx,priors(s,:),costs{s},alpha,"balacc",fixedMap);
        idxA = find(caches{f}.hpIndex==baseF{f}.hpIndex);
        AF{f} = choose_cached(caches{f},idxA,priors(s,:),costs{s},alpha,"voi",fixedMap);
        BF{f} = choose_cached(caches{f},allIdx,priors(s,:),costs{s},alpha,"voi",fixedMap);
    end
    ib = best_family(baseF,"balacc"); ia = best_family(AF,"voi");
    iB = best_family(BF,"voi");
    winners = {baseF{ib},AF{ia},BF{iB}}; familyIdx=[ib ia iB];
    baseVoi = winners{1}.ValVoI;
    for j = 1:3
        z=winners{j}; row=row+1;
        Scenario(row)=labels(s); Method(row)=methods(j); SelectedFamily(row)=families(familyIdx(j));
        Hyperparameters(row)=hp_string(z.hp); wMD(row)=z.w1; wSD(row)=z.w2;
        ValBalAcc(row)=z.ValBalAcc; ValVoI(row)=z.ValVoI;
        DeltaVoIVsBaseline(row)=z.ValVoI-baseVoi; DecisionMap(row)=map_string(z.DecisionMap);
        PriorND(row)=priors(s,1); PriorMD(row)=priors(s,2); PriorSD(row)=priors(s,3);
        MDConsequenceScale(row)=mdScale(s); SDConsequenceScale(row)=sdScale(s);
    end
end
T = table(Scenario,Method,PriorND,PriorMD,PriorSD,MDConsequenceScale, ...
    SDConsequenceScale,SelectedFamily,Hyperparameters,wMD,wSD,ValBalAcc, ...
    ValVoI,DeltaVoIVsBaseline,DecisionMap);
end

function idx = best_family(candidates,objective)
score=zeros(1,numel(candidates));
for i=1:numel(candidates)
    if objective=="balacc", score(i)=candidates{i}.ValBalAcc;
    else, score(i)=candidates{i}.ValVoI; end
end
[~,idx]=max(score);
end

function selected = choose_cached(cache,indices,piState,C,alpha,objective,fixedMap)
indices=indices(:); n=numel(indices); voi=zeros(n,1); maps=zeros(n,3);
for j=1:n
    M=reshape(cache.Mflat(indices(j),:),3,3);
    P=row_normalize(M,alpha);
    if isempty(fixedMap)
        [voi(j),~,~,maps(j,:)]=voi_from_confusion(P,piState,C);
    else
        maps(j,:)=fixedMap;
        [~,~,voi(j)]=evaluate_fixed_policy(P,piState,C,fixedMap);
    end
end
if objective=="balacc", score=cache.ValBalAcc(indices); else, score=voi; end
bestLocal=1;
for j=2:n
    idx=indices(j); idxBest=indices(bestLocal);
    better=score(j)>score(bestLocal)+1e-12;
    tied=abs(score(j)-score(bestLocal))<=1e-12;
    if tied && (cache.ValSDMiss(idx)<cache.ValSDMiss(idxBest)-1e-12 || ...
            (abs(cache.ValSDMiss(idx)-cache.ValSDMiss(idxBest))<=1e-12 && ...
            cache.ValNDMisclass(idx)<cache.ValNDMisclass(idxBest)))
        better=true;
    end
    if better, bestLocal=j; end
end
idx=indices(bestLocal);
selected=struct('hpIndex',cache.hpIndex(idx),'hp',cache.hpList(cache.hpIndex(idx)), ...
    'w1',cache.w1(idx),'w2',cache.w2(idx),'ValBalAcc',cache.ValBalAcc(idx), ...
    'ValVoI',voi(bestLocal),'DecisionMap',maps(bestLocal,:), ...
    'ValSDMiss',cache.ValSDMiss(idx),'ValNDMisclass',cache.ValNDMisclass(idx));
end

function [samples,CI,perReal] = cluster_bootstrap(ytrue,pred,realID,testIDs, ...
    methods,selected,piState,C,alpha,nBootstrap)
nR=numel(testIDs); nM=numel(methods); Mr=zeros(3,3,nR,nM);
for r=1:nR
    ix=realID==testIDs(r);
    for j=1:nM
        Mr(:,:,r,j)=confusionmat(ytrue(ix),pred(ix,j),'Order',[0 1 2]);
    end
end

% Realisation-specific descriptive values (not used for model selection).
RealisationID=zeros(nR*nM,1); Method=strings(nR*nM,1); VoI=zeros(nR*nM,1);
ExpectedCost=zeros(nR*nM,1); row=0;
for r=1:nR
    for j=1:nM
        row=row+1; P=row_normalize(Mr(:,:,r,j),alpha);
        [e,~,v]=evaluate_fixed_policy(P,piState,C,selected{j}.DecisionMap);
        RealisationID(row)=testIDs(r); Method(row)=methods(j); VoI(row)=v; ExpectedCost(row)=e;
    end
end
perReal=table(RealisationID,Method,VoI,ExpectedCost);

bootVoi=zeros(nBootstrap,nM);
for b=1:nBootstrap
    sampled=randi(nR,nR,1);
    for j=1:nM
        M=sum(Mr(:,:,sampled,j),3);
        P=row_normalize(M,alpha);
        [~,~,bootVoi(b,j)]=evaluate_fixed_policy(P,piState,C,selected{j}.DecisionMap);
    end
end
BootstrapID=(1:nBootstrap)';
samples=table(BootstrapID,bootVoi(:,1),bootVoi(:,2),bootVoi(:,3), ...
    bootVoi(:,2)-bootVoi(:,1),bootVoi(:,3)-bootVoi(:,2), ...
    'VariableNames',{'BootstrapID','VoI_Baseline','VoI_ApproachA','VoI_ApproachB', ...
    'Delta_AminusBaseline','Delta_BminusA'});

Metric=[methods,"Delta A - Baseline","Delta B - A"]';
V=[bootVoi,bootVoi(:,2)-bootVoi(:,1),bootVoi(:,3)-bootVoi(:,2)];
Mean=mean(V,1)'; Median=median(V,1)'; Lower95=prctile(V,2.5,1)';
Upper95=prctile(V,97.5,1)'; ProbabilityPositive=mean(V>0,1)';
CI=table(Metric,Mean,Median,Lower95,Upper95,ProbabilityPositive);
end

function plot_sensitivity_overview(priorT,costT,bootT,mdValues,sdValues, ...
    mdScales,sdScales,outFile,fixedThreeActionMode)
f=figure('Color','w','Visible','off','Position',[100 100 1300 850]);
tiledlayout(2,2,'Padding','compact','TileSpacing','compact');

nexttile;
Z=nan(numel(mdValues),numel(sdValues)); Aaction=nan(size(Z));
for im=1:numel(mdValues)
    for is=1:numel(sdValues)
        rr=abs(priorT.PriorMD-mdValues(im))<1e-12 & ...
            abs(priorT.PriorSD-sdValues(is))<1e-12 & priorT.Method=="Approach A";
        Z(im,is)=priorT.DeltaVoIVsBaseline(rr);
        if fixedThreeActionMode
            Aaction(im,is)=priorT.TestVoI(rr);
        else
            rb=abs(priorT.PriorMD-mdValues(im))<1e-12 & ...
                abs(priorT.PriorSD-sdValues(is))<1e-12 & priorT.Method=="Baseline";
            Aaction(im,is)=action_number(priorT.ActionPredSD(rb));
        end
    end
end
imagesc(1:numel(sdValues),1:numel(mdValues),Z); set(gca,'YDir','normal', ...
    'XTick',1:numel(sdValues),'XTickLabel',compose('%g',sdValues), ...
    'YTick',1:numel(mdValues),'YTickLabel',compose('%g',mdValues));
colorbar; xlabel('Prior p(SD)'); ylabel('Prior p(MD)');
title('\DeltaVoI: Approach A - Baseline');

nexttile;
imagesc(1:numel(sdValues),1:numel(mdValues),Aaction); set(gca,'YDir','normal', ...
    'XTick',1:numel(sdValues),'XTickLabel',compose('%g',sdValues), ...
    'YTick',1:numel(mdValues),'YTickLabel',compose('%g',mdValues));
cb=colorbar;
if fixedThreeActionMode
    xlabel('Prior p(SD)'); ylabel('Prior p(MD)');
    title('Approach A net policy value');
else
    clim([0.5 3.5]); cb.Ticks=[1 2 3]; cb.TickLabels={'None','Minor','Major'};
    xlabel('Prior p(SD)'); ylabel('Prior p(MD)'); title('Baseline action after predicted SD');
end

nexttile;
Zc=nan(numel(mdScales),numel(sdScales));
for im=1:numel(mdScales)
    for is=1:numel(sdScales)
        rr=abs(costT.MDConsequenceScale-mdScales(im))<1e-12 & ...
            abs(costT.SDConsequenceScale-sdScales(is))<1e-12 & costT.Method=="Approach A";
        Zc(im,is)=costT.DeltaVoIVsBaseline(rr);
    end
end
imagesc(sdScales,mdScales,Zc); set(gca,'YDir','normal'); colorbar;
xlabel('SD under-preparation scale'); ylabel('MD missed-consequence scale');
title('\DeltaVoI: consequence sensitivity');

nexttile;
histogram(bootT.Delta_AminusBaseline,35,'FaceColor',[0.16 0.45 0.72], ...
    'EdgeColor','none'); hold on; xline(0,'k--','LineWidth',1.2); grid on;
xlabel('\DeltaVoI: Approach A - Baseline'); ylabel('Bootstrap count');
title('Cluster bootstrap of 10 TEST realisations');

sgtitle('MC50 VoI sensitivity and independent-test uncertainty');
exportgraphics(f,outFile,'Resolution',220); close(f);
end

function n=action_number(s)
if s=="None", n=1; elseif s=="Minor", n=2; else, n=3; end
end

function [XtrZ,XteZ]=standardize_train_apply(Xtr,Xte)
mu=mean(Xtr,1); sig=std(Xtr,[],1); sig(sig==0)=1;
XtrZ=(Xtr-mu)./sig; XteZ=(Xte-mu)./sig;
end

function W=observation_weights(y,w0,w1,w2)
W=ones(size(y)); W(y==0)=w0; W(y==1)=w1; W(y==2)=w2;
end

function templ=make_template(hp)
switch lower(char(hp.KernelFunction))
    case 'linear'
        templ=templateSVM('KernelFunction','linear','Standardize',false, ...
            'BoxConstraint',hp.BoxConstraint);
    case 'polynomial'
        templ=templateSVM('KernelFunction','polynomial','PolynomialOrder',2, ...
            'KernelScale',hp.KernelScale,'Standardize',false,'BoxConstraint',hp.BoxConstraint);
    case 'rbf'
        templ=templateSVM('KernelFunction','rbf','KernelScale',hp.KernelScale, ...
            'Standardize',false,'BoxConstraint',hp.BoxConstraint);
    otherwise
        error('Unsupported kernel: %s',hp.KernelFunction);
end
end

function M=read_confusion_csv(filePath)
Q=readtable(filePath,'ReadRowNames',true);
M=Q{:,1:3};
end

function token=method_file_token(method)
if method=="Baseline", token='Baseline';
elseif method=="Approach A", token='ApproachA';
else, token='ApproachB'; end
end

function P=row_normalize(M,alpha)
P=M+alpha; P=P./sum(P,2);
end

function [voi,eNo,eInfo,bestAction]=voi_from_confusion(P,piState,C)
eNo=min(C*piState(:)); predProb=zeros(1,3); minCost=zeros(1,3); bestAction=zeros(1,3);
for pred=1:3
    predProb(pred)=sum(P(:,pred)'.*piState);
    numer=P(:,pred)'.*piState;
    if sum(numer)<=eps, post=piState; else, post=numer/sum(numer); end
    [minCost(pred),bestAction(pred)]=min(C*post(:));
end
eInfo=sum(predProb.*minCost); voi=eNo-eInfo;
end

function [eFixed,eNo,voi]=evaluate_fixed_policy(P,piState,C,map)
eNo=min(C*piState(:)); predProb=zeros(1,3); cost=zeros(1,3);
for pred=1:3
    predProb(pred)=sum(P(:,pred)'.*piState);
    numer=P(:,pred)'.*piState;
    if sum(numer)<=eps, post=piState; else, post=numer/sum(numer); end
    cost(pred)=C(map(pred),:)*post(:);
end
eFixed=sum(predProb.*cost); voi=eNo-eFixed;
end

function s=map_string(map)
actions=["None","Minor","Major"];
s=sprintf('predND->%s | predMD->%s | predSD->%s', ...
    actions(map(1)),actions(map(2)),actions(map(3)));
end

function s=hp_string(hp)
switch lower(char(hp.KernelFunction))
    case 'linear', s=sprintf('linear C=%g',hp.BoxConstraint);
    case 'polynomial', s=sprintf('poly2 C=%g KS=%g',hp.BoxConstraint,hp.KernelScale);
    case 'rbf', s=sprintf('rbf C=%g KS=%g',hp.BoxConstraint,hp.KernelScale);
    otherwise, s="Unknown";
end
end
