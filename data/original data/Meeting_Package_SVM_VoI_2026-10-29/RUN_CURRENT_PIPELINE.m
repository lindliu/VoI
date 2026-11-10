%% Current recommended SDOF SVM-VoI workflow
% The prepared 30,000-row feature table is already included. This runner
% checks the improved state/feature definition, rebuilds the 48-candidate
% bank, evaluates the independent TEST split, and regenerates the meeting
% comparison figure.

Evaluate_Improved_SDOF_Features;
Build_Improved_SDOF_Candidate_Bank;
Plot_Current_Results;
