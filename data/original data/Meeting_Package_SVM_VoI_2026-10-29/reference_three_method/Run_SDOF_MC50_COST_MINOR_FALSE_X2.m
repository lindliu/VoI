%% Alternative cost scenario: costly unnecessary local intervention
% The cost of taking the minor action when the true state is ND is doubled
% from 2,000 to 4,000 to include mobilization, shutdown, and follow-up
% inspection. All damage consequences and other intervention costs remain
% at their nominal values.

setenv('VOI_MC50','1');
setenv('VOI_FIXED3ACTION','0');
setenv('VOI_QUICK','0');
setenv('VOI_COST_SCENARIO','minor_false_x2');

Step2_DVU_VoI_CORRECTED_MATCHED_GROUPED;

% Step2 clears the workspace, but environment variables remain available.
Summarise_SDOF_MC50_VoI;
