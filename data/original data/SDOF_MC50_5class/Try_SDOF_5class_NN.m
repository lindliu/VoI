function [model, validation, test] = Try_SDOF_5class_NN(evaluateTest)
% Try_SDOF_5class_NN   Five stiffness-loss classes from six response features.
% [model,val] = Try_SDOF_5class_NN evaluates a small MLP on VALIDATION.
% [model,val,test] = Try_SDOF_5class_NN(true) also evaluates the same
% seeded training procedure on TEST. Use after settling on an architecture.
% Requires MATLAB and Statistics and Machine Learning Toolbox (fitcnet).

arguments
    evaluateTest (1,1) logical = false
end
dataDir = fileparts(mfilename('fullpath'));
T = readtable(fullfile(dataDir, 'SDOF_MC50_5class.csv'), 'TextType', 'string');
featureNames = {'log_f_peak', 'f_selected', 'e_high', ...
    'spectral_centroid', 'relative_bandwidth', 'log_a_peak'};
X = T{:,featureNames};
y = T.label;
classIDs = (0:4)';
trainRows = T.split == "TRAIN";
valRows = T.split == "VALIDATION";

rng(42,'twister');
% Standardization uses TRAIN. A uniform class prior gives minority levels
% equal importance for this classification experiment.
model = fitcnet(X(trainRows,:), y(trainRows), 'ClassNames', classIDs, ...
    'LayerSizes', [32 16], 'Activations', 'relu', 'Standardize', true, ...
    'Prior', 'uniform', 'Lambda', 1e-4, 'IterationLimit', 150);
validation = evaluateSplit("VALIDATION", y(valRows), predict(model, X(valRows,:)), classIDs);
test = [];
if evaluateTest
    testRows = T.split == "TEST";
    test = evaluateSplit("TEST", y(testRows), predict(model, X(testRows,:)), classIDs);
end
end

function result = evaluateSplit(splitName, truth, predicted, classIDs)
M = confusionmat(truth, predicted, 'Order', classIDs);
support = sum(M, 2);
recall = diag(M) ./ support;
result.accuracy = sum(diag(M)) / sum(support);
result.balancedAccuracy = mean(recall);
result.confusionMatrix = M;  % rows=true labels, columns=predicted labels 0..4
result.byClass = table(classIDs, support, recall, ...
    'VariableNames', {'label', 'n', 'recall'});
fprintf('%s | Accuracy %.2f%% | Balanced accuracy %.2f%%\n', ...
    splitName, 100*result.accuracy, 100*result.balancedAccuracy);
disp(result.byClass);
end
