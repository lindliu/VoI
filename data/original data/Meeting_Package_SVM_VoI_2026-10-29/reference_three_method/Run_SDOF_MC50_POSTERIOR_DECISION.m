%% Run MC50 with confusion-likelihood Bayesian decision optimisation
% The SVM output is a discrete information signal.  For each predicted
% label, the validation confusion matrix supplies P(signal | state); the
% engineering prior converts this to P(state | signal), and the action
% with minimum posterior expected cost is selected.
%
% This runner explicitly disables the prescribed label-to-action mapping.

setenv('VOI_MC50','1');
setenv('VOI_FIXED3ACTION','0');
setenv('VOI_QUICK','0');
setenv('VOI_COST_SCENARIO','nominal');

Step2_DVU_VoI_CORRECTED_MATCHED_GROUPED;

% Step2 clears the workspace, but environment variables remain available.
Summarise_SDOF_MC50_VoI;
