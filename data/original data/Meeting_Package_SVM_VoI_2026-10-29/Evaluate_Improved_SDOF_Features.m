%% Evaluate a physically interpretable feature set for three-state SDOF recognition.
% Labels are instantaneous stiffness-loss bands, not trajectory identities:
%   ND: loss < 2%, MD: 2% <= loss < 15%, SD: loss >= 15%.
% Features use measured-response quantities only. k_value is used solely to
% construct simulation ground-truth labels and is never passed to the model.

clear; clc;
scriptPath = mfilename('fullpath');
projectDir = fileparts(scriptPath);
T = readtable(fullfile(projectDir,'SDOF_MC50','SDOF_MC50_features.csv'));

sourceLabel = string(T.label);
Tnd = T(sourceLabel=="ND",{'time_index','k_value'});
[found,loc] = ismember(T.time_index,Tnd.time_index);
assert(all(found),'Every row must have a paired ND reference group.');
stiffnessLoss = 1-T.k_value./Tnd.k_value(loc);

y = zeros(height(T),1);
ndThreshold = 0.02;
sdThreshold = 0.15;
y(stiffnessLoss>=ndThreshold) = 1;
y(stiffnessLoss>=sdThreshold) = 2;
stateNames = ["ND","MD","SD"];

relativeBandwidth = T.spectral_bandwidth./max(T.spectral_centroid,eps);
X = [log(max(T.f_peak,eps)), T.f_selected, T.e_high, ...
    T.spectral_centroid, relativeBandwidth, log(max(T.a_peak,eps))];
featureNames = ["log_f_peak","f_selected","e_high", ...
    "spectral_centroid","relative_bandwidth","log_a_peak"];

split = upper(string(T.split));
idxTrain = split=="TRAIN";
idxValidation = split=="VALIDATION";
idxTest = split=="TEST";

fprintf('Feature set: %s\n',strjoin(featureNames,', '));
fprintf('Loss thresholds: ND < %.1f%%, MD %.1f-%.1f%%, SD >= %.1f%%\n', ...
    100*ndThreshold,100*ndThreshold,100*sdThreshold,100*sdThreshold);
for c = 0:2
    fprintf('%s counts TRAIN/VAL/TEST: %d / %d / %d\n',stateNames(c+1), ...
        sum(y(idxTrain)==c),sum(y(idxValidation)==c),sum(y(idxTest)==c));
end

learner = templateSVM( ...
    'KernelFunction','polynomial', ...
    'PolynomialOrder',2, ...
    'BoxConstraint',1, ...
    'KernelScale',1, ...
    'Standardize',false);

[modelValidation,mu,sigma] = train_model( ...
    X(idxTrain,:),y(idxTrain),learner);
predValidation = predict(modelValidation,(X(idxValidation,:)-mu)./sigma);
Mvalidation = confusionmat(y(idxValidation),predValidation,'Order',[0 1 2]);
validationRecall = diag(Mvalidation)./sum(Mvalidation,2);
validationBA = mean(validationRecall);

idxDev = idxTrain|idxValidation;
[modelTest,mu,sigma] = train_model(X(idxDev,:),y(idxDev),learner);
predTest = predict(modelTest,(X(idxTest,:)-mu)./sigma);
Mtest = confusionmat(y(idxTest),predTest,'Order',[0 1 2]);
testRecall = diag(Mtest)./sum(Mtest,2);
testBA = mean(testRecall);

fprintf('\nVALIDATION confusion matrix [true rows, predicted columns]\n');
disp(Mvalidation);
fprintf('VALIDATION recall ND/MD/SD: %.4f %.4f %.4f | BA %.6f\n', ...
    validationRecall(1),validationRecall(2),validationRecall(3),validationBA);
fprintf('\nTEST confusion matrix [true rows, predicted columns]\n');
disp(Mtest);
fprintf('TEST recall ND/MD/SD: %.4f %.4f %.4f | BA %.6f\n', ...
    testRecall(1),testRecall(2),testRecall(3),testBA);

function [model,mu,sigma] = train_model(X,y,learner)
mu = mean(X,1);
sigma = std(X,0,1);
sigma(sigma<eps) = 1;
Xz = (X-mu)./sigma;
weights = zeros(size(y));
for c = 0:2
    weights(y==c) = numel(y)/(3*sum(y==c));
end
model = fitcecoc(Xz,y,'Learners',learner, ...
    'Coding','onevsone','Weights',weights);
end
