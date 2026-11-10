function summary = Generate_SDOF_MC50(varargin)
%GENERATE_SDOF_MC50 Generate paired Monte Carlo SDOF feature trajectories.
%
% The default run creates 50 conditionally independent stochastic response
% realisations.  Every realisation contains 200 matched time groups and every
% time group contains D1, D31 and D33 under the same ambient excitation.
% Long-term/intermittent live-load histories and short-record excitations are
% regenerated independently for each realisation.  The source benchmark's
% temperature history and D31/D33 progressive-damage ratios are retained.
%
% No raw acceleration files are kept.  The same 13 features used by
% Step2_DVU_VoI_CORRECTED_MATCHED_GROUPED.m are extracted immediately and
% written to one CSV per realisation.  This makes the run restartable and
% avoids creating hundreds of gigabytes of H5 data.
%
% Default full run:
%   Generate_SDOF_MC50
%
% Small verification run:
%   Generate_SDOF_MC50('NRealizations',2,'NTimeGroups',3, ...
%       'SignalMinutes',0.25,'MaxAttempts',1,'UseParallel',false, ...
%       'OutputDir',fullfile(pwd,'SDOF_MC50_QUICK'))
%
% Important interpretation:
%   These are independent load/excitation/noise realisations conditioned on
%   the benchmark temperature and damage trajectories.  They must not be
%   described as 50 independent physical structures or 50 independently
%   measured temperature histories.

scriptPath = mfilename('fullpath');
projectDir = fileparts(scriptPath);
if isempty(projectDir)
    projectDir = pwd;
end

p = inputParser;
p.FunctionName = mfilename;
addParameter(p,'NRealizations',50,@(x)isscalar(x) && x>=2 && x==round(x));
addParameter(p,'NTimeGroups',200,@(x)isscalar(x) && x>=2 && x==round(x));
addParameter(p,'SignalMinutes',3,@(x)isscalar(x) && x>0);
addParameter(p,'SamplingFrequency',100,@(x)isscalar(x) && x>20);
addParameter(p,'MasterSeed',20260818,@(x)isscalar(x) && x>=0 && x==round(x));
addParameter(p,'MaxAttempts',10,@(x)isscalar(x) && x>=1 && x==round(x));
addParameter(p,'PeakToleranceHz',0.1,@(x)isscalar(x) && x>0);
addParameter(p,'UseParallel',true,@(x)islogical(x) && isscalar(x));
addParameter(p,'MaxWorkers',[],@(x)isempty(x) || (isscalar(x) && x>=1 && x==round(x)));
addParameter(p,'Resume',true,@(x)islogical(x) && isscalar(x));
addParameter(p,'OutputDir',fullfile(projectDir,'SDOF_MC50'), ...
    @(x)ischar(x) || (isstring(x) && isscalar(x)));
parse(p,varargin{:});
cfg = p.Results;
cfg.OutputDir = char(cfg.OutputDir);

featureNames = { ...
    'rms','std','peak','crest','kurtosis','skewness', ...
    'f_peak','a_peak','spectral_centroid','spectral_bandwidth', ...
    'e_low','e_mid','e_high'};
classNames = ["D1","D31","D33"];
labels = ["ND","MD","SD"];

if ~isfolder(cfg.OutputDir)
    mkdir(cfg.OutputDir);
end
trajectoryDir = fullfile(cfg.OutputDir,'trajectories');
if ~isfolder(trajectoryDir)
    mkdir(trajectoryDir);
end

%% Load the published physical trajectories.
kmDir = fullfile(projectDir,'input','input','km_pairs');
loadFile = fullfile(projectDir,'input','input','load','1_totLoad.txt');
requiredFiles = { ...
    fullfile(kmDir,'1_km_D1.txt'), ...
    fullfile(kmDir,'5_km_D31.txt'), ...
    fullfile(kmDir,'7_km_D33.txt'), ...
    loadFile};
for i = 1:numel(requiredFiles)
    if ~isfile(requiredFiles{i})
        error('Required source file was not found: %s',requiredFiles{i});
    end
end

kmD1 = readmatrix(requiredFiles{1},'FileType','text');
kmD31 = readmatrix(requiredFiles{2},'FileType','text');
kmD33 = readmatrix(requiredFiles{3},'FileType','text');
validateattributes(kmD1,{'double'},{'2d','ncols',2,'finite','positive'});
validateattributes(kmD31,{'double'},{'2d','ncols',2,'finite','positive'});
validateattributes(kmD33,{'double'},{'2d','ncols',2,'finite','positive'});
if size(kmD31,1) ~= size(kmD33,1)
    error('D31 and D33 source trajectories have different lengths.');
end

sourceOffset = size(kmD1,1) - size(kmD31,1);
if sourceOffset < 0
    error('D1 is shorter than the progressive-damage trajectories.');
end
kmD1Common = kmD1(sourceOffset+1:sourceOffset+size(kmD31,1),:);
nCommon = size(kmD31,1);
if cfg.NTimeGroups > nCommon
    error('NTimeGroups=%d exceeds the %d shared source times.', ...
        cfg.NTimeGroups,nCommon);
end

selectedPos = unique(round(linspace(1,nCommon,cfg.NTimeGroups)),'stable');
if numel(selectedPos) ~= cfg.NTimeGroups
    error('Even time selection did not produce the requested number of groups.');
end
sourceTimeIndex = sourceOffset + selectedPos - 1; % zero-based H5-style index

kRatio = [ones(nCommon,1), ...
    kmD31(:,1)./kmD1Common(:,1), kmD33(:,1)./kmD1Common(:,1)];
mRatio = [ones(nCommon,1), ...
    kmD31(:,2)./kmD1Common(:,2), kmD33(:,2)./kmD1Common(:,2)];
baseKSelected = kmD1Common(selectedPos,1);
kRatioSelected = kRatio(selectedPos,:);
mRatioSelected = mRatio(selectedPos,:);

loadTable = readtable(loadFile,'FileType','text','Delimiter','\t');
requiredLoadColumns = {'TotLoad','LiveLoadLT','LiveLoadST'};
if ~all(ismember(requiredLoadColumns,loadTable.Properties.VariableNames))
    error('The source load file does not contain the expected columns.');
end
permanentLoad = median(loadTable.TotLoad - ...
    loadTable.LiveLoadLT - loadTable.LiveLoadST,'omitnan');
if ~(isfinite(permanentLoad) && permanentLoad > 0)
    error('Could not infer a valid permanent load from the source data.');
end

%% Store a reproducible configuration record.
config = cfg;
config.ProjectDir = projectDir;
config.KMDirectory = kmDir;
config.SourceOffset = sourceOffset;
config.SourceCommonGroups = nCommon;
config.SelectedSourceTimeIndex = sourceTimeIndex(:);
config.FeatureNames = featureNames;
config.ClassNames = classNames;
config.Labels = labels;
config.PermanentLoadN = permanentLoad;
config.Interpretation = [ ...
    "Independent stochastic load/excitation/noise realisations ", ...
    "conditioned on the source temperature and damage trajectories."];
save(fullfile(cfg.OutputDir,'generation_config.mat'),'config');
write_json(fullfile(cfg.OutputDir,'generation_config.json'),config);

%% Initialise filters and, optionally, a process-based parallel pool.
fs = cfg.SamplingFrequency;
nSamples = round(cfg.SignalMinutes*60*fs);
if nSamples < 1024
    warning('Only %d samples per signal: spectral resolution differs from the full run.',nSamples);
end
[bHuman,aHuman] = butter(3,[1.2 4.8]/(0.5*fs),'bandpass');
[bTraffic,aTraffic] = butter(3,[7 15]/(0.5*fs),'bandpass');
simCfg = struct( ...
    'fs',fs, ...
    'nSamples',nSamples, ...
    'zeta',0.05, ...
    'gravity',9.81, ...
    'sigmaProcessForce',1e-6, ...
    'humanAmplitude',[5e-6 5e-4]/3, ...
    'trafficAmplitude',[1e-6 2e-4]/3, ...
    'bHuman',bHuman, ...
    'aHuman',aHuman, ...
    'bTraffic',bTraffic, ...
    'aTraffic',aTraffic, ...
    'maxAttempts',cfg.MaxAttempts, ...
    'peakToleranceHz',cfg.PeakToleranceHz);

parallelActive = false;
if cfg.UseParallel && license('test','Distrib_Computing_Toolbox')
    pool = gcp('nocreate');
    if isempty(pool)
        if isempty(cfg.MaxWorkers)
            pool = parpool('Processes');
        else
            pool = parpool('Processes',cfg.MaxWorkers);
        end
    elseif ~isempty(cfg.MaxWorkers) && pool.NumWorkers ~= cfg.MaxWorkers
        warning(['An existing pool has %d workers; MaxWorkers=%d was not applied. ', ...
            'Delete the pool first if an exact worker count is required.'], ...
            pool.NumWorkers,cfg.MaxWorkers);
    end
    parallelActive = ~isempty(pool);
elseif cfg.UseParallel
    warning('Parallel Computing Toolbox is unavailable; running serially.');
end

fprintf('\nSDOF Monte Carlo feature generation\n');
fprintf('Realisations: %d | matched times/realisation: %d | rows expected: %d\n', ...
    cfg.NRealizations,cfg.NTimeGroups,3*cfg.NRealizations*cfg.NTimeGroups);
fprintf('Signal: %.3f min at %.1f Hz | samples/signal: %d\n', ...
    cfg.SignalMinutes,fs,nSamples);
fprintf('Parallel active: %d | output: %s\n\n',parallelActive,cfg.OutputDir);

%% Generate one restartable trajectory file at a time.
runTimer = tic;
for realizationId = 1:cfg.NRealizations
    trajectoryFile = fullfile(trajectoryDir, ...
        sprintf('trajectory_%03d.csv',realizationId));
    if cfg.Resume && is_valid_trajectory_file(trajectoryFile,cfg.NTimeGroups,featureNames)
        fprintf('Realisation %03d/%03d already complete; skipped.\n', ...
            realizationId,cfg.NRealizations);
        continue
    end

    loadSeed = bounded_seed(cfg.MasterSeed + 1000003*realizationId);
    massAll = generate_mass_trajectory(size(kmD1,1),permanentLoad,loadSeed);
    massSelected = massAll(sourceTimeIndex+1);
    kStates = baseKSelected .* kRatioSelected;
    mStates = massSelected .* mRatioSelected;

    featureCells = cell(cfg.NTimeGroups,1);
    fPeakCells = cell(cfg.NTimeGroups,1);
    attemptUsed = nan(cfg.NTimeGroups,1);
    responseSeeds = nan(cfg.NTimeGroups,1);

    if parallelActive
        parfor timeId = 1:cfg.NTimeGroups
            responseSeed = bounded_seed(cfg.MasterSeed + ...
                1000003*realizationId + 1009*timeId);
            [featureCells{timeId},attemptUsed(timeId),fPeakCells{timeId}] = ...
                simulate_paired_group(kStates(timeId,:),mStates(timeId,:), ...
                responseSeed,simCfg);
            responseSeeds(timeId) = responseSeed;
        end
    else
        for timeId = 1:cfg.NTimeGroups
            responseSeed = bounded_seed(cfg.MasterSeed + ...
                1000003*realizationId + 1009*timeId);
            [featureCells{timeId},attemptUsed(timeId),fPeakCells{timeId}] = ...
                simulate_paired_group(kStates(timeId,:),mStates(timeId,:), ...
                responseSeed,simCfg);
            responseSeeds(timeId) = responseSeed;
        end
    end

    F = vertcat(featureCells{:});
    selectedFPeak = vertcat(fPeakCells{:});
    nRows = 3*cfg.NTimeGroups;
    T = array2table(F,'VariableNames',featureNames);
    T.label = repmat(labels(:),cfg.NTimeGroups,1);
    T.dataset = repmat(classNames(:),cfg.NTimeGroups,1);
    T.filename = strings(nRows,1);
    T.time_index = nan(nRows,1);
    T.realization_id = repmat(realizationId,nRows,1);
    T.state_index = repelem((1:cfg.NTimeGroups)',3);
    T.source_time_index = repelem(sourceTimeIndex(:),3);
    T.split = repmat(realization_split(realizationId,cfg.NRealizations),nRows,1);
    T.load_seed = repmat(loadSeed,nRows,1);
    T.response_seed = repelem(responseSeeds,3);
    T.selected_attempt = repelem(attemptUsed,3);
    T.k_value = reshape(kStates.',[],1);
    T.m_value = reshape(mStates.',[],1);
    T.f_analytic = sqrt(T.k_value./T.m_value)/(2*pi);
    T.f_selected = selectedFPeak;

    for timeId = 1:cfg.NTimeGroups
        rows = (3*timeId-2):(3*timeId);
        groupId = (realizationId-1)*100000 + sourceTimeIndex(timeId);
        T.time_index(rows) = groupId;
        for c = 1:3
            T.filename(rows(c)) = sprintf('mc_r%03d_t%05d_%s', ...
                realizationId,sourceTimeIndex(timeId),classNames(c));
        end
    end

    if any(~isfinite(T{:,featureNames}),'all')
        error('Non-finite features were produced for realisation %d.',realizationId);
    end
    writetable(T,trajectoryFile);
    fprintf('Realisation %03d/%03d saved | elapsed %.1f min\n', ...
        realizationId,cfg.NRealizations,toc(runTimer)/60);
end

%% Combine trajectory files and verify the complete design.
allTables = cell(cfg.NRealizations,1);
for realizationId = 1:cfg.NRealizations
    trajectoryFile = fullfile(trajectoryDir, ...
        sprintf('trajectory_%03d.csv',realizationId));
    if ~is_valid_trajectory_file(trajectoryFile,cfg.NTimeGroups,featureNames)
        error('Missing or invalid completed trajectory: %s',trajectoryFile);
    end
    allTables{realizationId} = readtable(trajectoryFile,'TextType','string');
end
Tall = vertcat(allTables{:});
validate_combined_table(Tall,cfg,featureNames);

combinedCsv = fullfile(cfg.OutputDir,'SDOF_MC50_features.csv');
combinedMat = fullfile(cfg.OutputDir,'SDOF_MC50_features.mat');
writetable(Tall,combinedCsv);
save(combinedMat,'Tall','config','-v7.3');

validationFile = fullfile(cfg.OutputDir,'SDOF_MC50_validation.txt');
fid = fopen(validationFile,'w');
if fid < 0
    error('Could not create validation report: %s',validationFile);
end
cleanupFile = onCleanup(@()fclose(fid));
peakError = abs(Tall.f_selected-Tall.f_analytic);
fprintf(fid,'SDOF MC50 validation report\n');
fprintf(fid,'Rows: %d\n',height(Tall));
fprintf(fid,'Realisations: %d\n',numel(unique(Tall.realization_id)));
fprintf(fid,'Matched groups per realisation: %d\n',cfg.NTimeGroups);
fprintf(fid,'Rows per matched group: 3\n');
fprintf(fid,'Features: %d\n',numel(featureNames));
fprintf(fid,'Peak tolerance pass rate: %.6f\n',mean(peakError<=cfg.PeakToleranceHz));
fprintf(fid,'Mean absolute peak error [Hz]: %.6f\n',mean(peakError));
fprintf(fid,'Maximum absolute peak error [Hz]: %.6f\n',max(peakError));
fprintf(fid,'Total elapsed [min]: %.3f\n',toc(runTimer)/60);
clear cleanupFile

summary = struct;
summary.Rows = height(Tall);
summary.Realisations = cfg.NRealizations;
summary.TimeGroupsPerRealisation = cfg.NTimeGroups;
summary.CombinedCsv = combinedCsv;
summary.CombinedMat = combinedMat;
summary.ValidationReport = validationFile;
summary.ElapsedMinutes = toc(runTimer)/60;

fprintf('\nGeneration complete.\nCSV: %s\nMAT: %s\n',combinedCsv,combinedMat);
end

function mass = generate_mass_trajectory(nHours,permanentLoad,seed)
% Reproduce the stochastic live-load model in code/1_EOVs.ipynb.
oldRng = rng;
cleanupRng = onCleanup(@()rng(oldRng));
rng(seed,'twister');

A_s = 30;
g = 9.81;
factorVariance = 2;
mLt = 3;
su = 0.15/factorVariance;
sv = 0.3/factorVariance;
kArea = 1;
A0 = 20;
Aratio = A0/A_s;
sLt = sqrt(su^2 + sv^2*kArea*Aratio);
lambdaLt = 0.1;
mSt = 0.3;
sU = 0.4/factorVariance;
sSt = sqrt(sU^2*kArea*Aratio);
niSt = 5;
rhoSt = 5;
alphaLt = (mLt/sLt)^2;
thetaLt = sLt^2/mLt;
alphaSt = (mSt/sSt)^2;
thetaSt = sSt^2/mSt;

time = (0:nHours-1)';
sustained = zeros(nHours,1);
intermittent = zeros(nHours,1);

currentTime = 0;
while currentTime < nHours
    interval = -log(max(rand,realmin))*lambdaLt*365*24;
    interval = min(interval,nHours-currentTime);
    intensity = randg(alphaLt)*thetaLt;
    mask = time>=currentTime & time<currentTime+interval;
    sustained(mask) = intensity;
    currentTime = currentTime + interval;
end

currentTime = 0;
while currentTime < nHours
    interval = -log(max(rand,realmin))*(1/niSt)*365*24;
    currentTime = currentTime + interval;
    if currentTime >= nHours
        break
    end
    intensity = randg(alphaSt)*thetaSt;
    intermittent(abs(time-currentTime)<=rhoSt) = intensity;
end

totalLiveLoad = (sustained+intermittent)*1e3*A_s;
mass = (permanentLoad+totalLiveLoad)/g;
clear cleanupRng
end

function [bestFeatures,attemptUsed,bestPeaks] = simulate_paired_group(kVec,mVec,seed,cfg)
fAnalytic = sqrt(kVec./mVec)/(2*pi);
bestScore = inf;
bestFeatures = nan(3,13);
bestPeaks = nan(3,1);
attemptUsed = 1;

for attempt = 1:cfg.maxAttempts
    attemptSeed = bounded_seed(seed + 104729*attempt);
    stream = RandStream('mt19937ar','Seed',attemptSeed);
    sigmaHuman = cfg.humanAmplitude(1) + ...
        diff(cfg.humanAmplitude)*rand(stream);
    sigmaTraffic = cfg.trafficAmplitude(1) + ...
        diff(cfg.trafficAmplitude)*rand(stream);
    whiteHuman = sigmaHuman*randn(stream,cfg.nSamples,1);
    whiteTraffic = sigmaTraffic*randn(stream,cfg.nSamples,1);
    inputAcceleration = filtfilt(cfg.bHuman,cfg.aHuman,whiteHuman) + ...
        filtfilt(cfg.bTraffic,cfg.aTraffic,whiteTraffic);

    candidateFeatures = nan(3,13);
    candidatePeaks = nan(3,1);
    for c = 1:3
        noiseStream = RandStream('mt19937ar','Seed', ...
            bounded_seed(attemptSeed+10007*c));
        processForce = cfg.sigmaProcessForce*randn(noiseStream,cfg.nSamples,1);
        force = inputAcceleration*mVec(c)*cfg.gravity + processForce;
        acc = simulate_sdof_acceleration(kVec(c),mVec(c),force,cfg.fs,cfg.zeta);
        candidateFeatures(c,:) = extract_shm_features(acc,cfg.fs);
        candidatePeaks(c) = selection_peak(acc,cfg.fs);
    end

    score = sum(abs(candidatePeaks(:)-fAnalytic(:)));
    if score < bestScore
        bestScore = score;
        bestFeatures = candidateFeatures;
        bestPeaks = candidatePeaks;
        attemptUsed = attempt;
    end
    if all(abs(candidatePeaks(:)-fAnalytic(:))<=cfg.peakToleranceHz)
        return
    end
end
end

function acc = simulate_sdof_acceleration(k,m,force,fs,zeta)
omegaN = sqrt(k/m);
c = 2*zeta*m*omegaN;
A = [0 1; -k/m -c/m];
B = [0; 1/m];
C = [-k/m -c/m];
D = 1/m;
dt = 1/fs;
Ad = expm(A*dt);
Bd = A\((Ad-eye(2))*B);
[num,den] = ss2tf(Ad,Bd,C,D);
acc = filter(num,den,force(:));
end

function fPeak = selection_peak(acc,fs)
nseg = min(4096,numel(acc));
noverlap = floor(nseg/2);
[pxx,f] = pwelch(acc,hann(nseg),noverlap,nseg,fs);
[~,idx] = max(pxx);
fPeak = f(idx);
end

function feat = extract_shm_features(acc,fs)
acc = double(acc(:));
acc = acc(isfinite(acc));
if isempty(acc)
    error('Acceleration signal is empty after finite-value filtering.');
end
acc = acc-mean(acc);

rmsVal = rms(acc);
stdVal = std(acc);
peakVal = max(abs(acc));
crestVal = peakVal/(rmsVal+eps);
kurtVal = kurtosis(acc);
skewVal = skewness(acc);

nperseg = min(1024,numel(acc));
if nperseg < 16
    error('Acceleration signal is too short for spectral extraction.');
end
[pxx,f] = pwelch(acc,hamming(nperseg),[],[],fs);
keep = f>0.05;
f = f(keep);
pxx = pxx(keep);
[aPeak,idxMax] = max(pxx);
fPeak = f(idxMax);
pSum = sum(pxx)+eps;
centroid = sum(f.*pxx)/pSum;
bandwidth = sqrt(sum(((f-centroid).^2).*pxx)/pSum);
eLow = sum(pxx(f>=0.05 & f<2.0))/pSum;
eMid = sum(pxx(f>=2.0 & f<5.0))/pSum;
eHigh = sum(pxx(f>=5.0 & f<10.0))/pSum;

feat = [rmsVal,stdVal,peakVal,crestVal,kurtVal,skewVal, ...
    fPeak,aPeak,centroid,bandwidth,eLow,eMid,eHigh];
end

function split = realization_split(realizationId,nRealizations)
nTest = max(1,round(0.20*nRealizations));
nDev = nRealizations-nTest;
nTrain = max(1,round(0.70*nDev));
if realizationId <= nTrain
    split = "TRAIN";
elseif realizationId <= nDev
    split = "VALIDATION";
else
    split = "TEST";
end
end

function seed = bounded_seed(value)
maxSeed = double(intmax('int32'))-1;
seed = mod(double(value),maxSeed-1)+1;
end

function tf = is_valid_trajectory_file(filePath,nTimeGroups,featureNames)
tf = false;
if ~isfile(filePath)
    return
end
try
    T = readtable(filePath,'TextType','string');
    required = [string(featureNames),"label","dataset","time_index", ...
        "realization_id","source_time_index"];
    tf = height(T)==3*nTimeGroups && ...
        all(ismember(required,string(T.Properties.VariableNames))) && ...
        all(isfinite(T{:,featureNames}),'all') && ...
        numel(unique(T.time_index))==nTimeGroups;
catch
    tf = false;
end
end

function validate_combined_table(T,cfg,featureNames)
expectedRows = 3*cfg.NRealizations*cfg.NTimeGroups;
if height(T) ~= expectedRows
    error('Combined table has %d rows; expected %d.',height(T),expectedRows);
end
if numel(unique(T.realization_id)) ~= cfg.NRealizations
    error('Combined table does not contain the requested realisations.');
end
if any(~isfinite(T{:,featureNames}),'all')
    error('Combined feature matrix contains NaN or Inf.');
end
groups = unique(T.time_index);
if numel(groups) ~= cfg.NRealizations*cfg.NTimeGroups
    error('Unexpected number of matched Monte Carlo groups.');
end
for i = 1:numel(groups)
    rows = T.time_index==groups(i);
    if sum(rows)~=3 || ~isequal(sort(upper(string(T.dataset(rows)))),["D1";"D31";"D33"])
        error('Matched group %.0f does not contain exactly D1/D31/D33.',groups(i));
    end
end
splitByRealization = groupsummary(T,'realization_id','numunique','split');
if any(splitByRealization.numunique_split~=1)
    error('A realisation appears in more than one TRAIN/VALIDATION/TEST split.');
end
end

function write_json(filePath,value)
jsonText = jsonencode(value,'PrettyPrint',true);
fid = fopen(filePath,'w');
if fid < 0
    error('Could not create JSON configuration: %s',filePath);
end
cleanupFile = onCleanup(@()fclose(fid));
fprintf(fid,'%s',jsonText);
clear cleanupFile
end
