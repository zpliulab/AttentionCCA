% ----------------------------------------
% Author: Md Mamunur Rashid <mamun.stat92@gmail.com>
% Date: SEP 25, 2023
% ----------------------------------------

% close all
clear all
clc

% add data path
addpath('data/');
addpath('SupervisedPCA');
% Turns Warning Off
warning('off','all');

%% attach necessary folders: data, models, others
% ====================
ResultsFile = 'momlin_out';
if ~isdir(ResultsFile)
    mkdir(ResultsFile);
end


% =======
global scale ;

scale = "zscore";


X_1 = importdata('mrna_for_matlab_0.csv');    % 
X_2 = importdata('microRNA_for_matlab_0.csv');
X_3 = importdata('methylation_for_matlab_0.csv');
X_1_nor = normalize(X_1, scale); 
X_2_nor = normalize(X_2, scale); 
X_3_nor = normalize(X_3, scale); 

feature_1 = importdata('methylation_name_for_matlab_0.csv'); 
Feature_1 = transpose(feature_1)
feature_2 = importdata('microRNA_name_for_matlab_0.csv'); 
Feature_2 = transpose(feature_2)
feature_3 = importdata('mrna_name_for_matlab_0.csv'); 
Feature_3 = transpose(feature_3)
[n, p1] = size(X_1);       
[~, p2] = size(X_2);      
[~, p3] = size(X_3);      
label = importdata('label_for_matlab_0.csv')
Class_b = [string(label)=='1' string(label)=='2'...
    string(label)=='3' string(label)=='4'];
Z = double(Class_b);
opts.lambda_u = 0.80;            % L1-norm for X

% weight :v1_3 for DNA, Clinic, TiME, Path
opts.lambda_v1 = 0.60;          % L1-norm for Y1 
opts.lambda_v2 = 0.60;          % L1-norm for Y2



% Adjust co-expressed module
opts.beta = 0.5;            % GN-norm for X dependency (3)
n_class = length(unique(label)); 
trainData.n_class = n_class;
testData.n_class = n_class;
%% ::::::::::::::: Run Main Algorithm M2SCCA  ::::::::::::::::::::::::::

% initiations
nModels = 5;      % Number of MOMLIN modules to run
k_fold = 3;       % Cross-validation number for MOMLIN
dOut_AUCs = {};
    

for ii = 1:1:nModels
% Kfold cross validation based on 70% train Data

indices = cvpartition(label,'KFold',k_fold,'Stratify',true);

for k = 1 : indices.NumTestSets
    fprintf('[conduct fold %d ', k);

    % Split training data and test data
    idx_test = indices.test(k);
    idx_train = ~idx_test;    

    % save reapative random indices for further use
    rCVF_train(:,k,ii) = idx_train;
    rCVF_test(:,k,ii) = idx_test;

    trainData.n_class = n_class;
    testData.n_class = n_class;

    % training sets
    trainData.X{1,1} = X_1(idx_train, :);    
    trainData.X{2,1} = X_1(idx_train, :);    

    trainData.Y{1,1} = X_2(idx_train, :);    % mutation
    trainData.Y{2,1} = X_3(idx_train, :);    % clinic

    trainData.Z = Z(idx_train, :);

    % testing sets
    testData.X{1,1} = X_1(idx_test, :);   % mRNA
    testData.X{2,1} = X_1(idx_test, :);

    testData.Y{1,1} = X_2(idx_test, :);  % mutation
    testData.Y{2,1} = X_3(idx_test, :);  % clinic
    testData.Z = Z(idx_test, :);


    %% Train model
    tic;

    [U(:,:,k), V] = momlin_main1(trainData, opts);

    V1(:,:,k) = V{1};
    V2(:,:,k) = V{2};

    time(k, 1) = toc;

    %% Calculate canonical correlation coefficients (CCCs)
    CCCs_train = calcCCC_2(trainData, U(:, :, k), V);
    CCCs_train1(:,:,k) = CCCs_train{1}; % RNA-Mutatiion
    CCCs_train2(:,:,k) = CCCs_train{2}; % RNA-clinical

    CCCs_test = calcCCC_2(testData, U(:, :, k), V);
    CCCs_test1(:,:,k) = CCCs_test{1}; % mRNA-mutation
    CCCs_test2(:,:,k) = CCCs_test{2}; % mRNA-clinical

    fprintf('(%.2fs)]\n', time(k));

end 

U_mean_i(:,:,ii) = mean(U,3);
V1_mean_i(:,:,ii) = mean(V1,3);
V2_mean_i(:,:,ii) = mean(V2,3);



mean_CCCs_train_i(1,:,ii) = mean(CCCs_train1,3);
mean_CCCs_train_i(2,:,ii) = mean(CCCs_train2,3);


mean_CCCs_test_i(1,:,ii) = mean(CCCs_test1,3);
mean_CCCs_test_i(2,:,ii) = mean(CCCs_test2,3);

end
% ------ Calculate Canonical Weights -----------
U_mean = sum(U_mean_i, 3)./sqrt(sum(sum(U_mean_i, 3).^2,1)); % mRNA
% ---------
V1_mean = sum(V1_mean_i, 3)./sqrt(sum(sum(V1_mean_i, 3).^2,1)); % Dana
% ---------
V2_mean = sum(V2_mean_i, 3)./sqrt(sum(sum(V2_mean_i, 3).^2,1)); % Clinical

% Correlation
% training
CCCs_mean_train = mean(mean_CCCs_train_i,3);  % mRNA-DNA
% testing
CCCs_mean_test = mean(mean_CCCs_test_i,3);  % mRNA-DNA

% save MOMLIN loadings
% save(strcat(ResultsFile,"/result_momlin.mat"))



    %%  canonical weight heatmap vis. 
    figure(); colormap(jet);
    caxis_range = 0.50;
    subplot(3, 1, 1); imagesc(U_mean', [-caxis_range caxis_range]);
    colorbar('Ticks', [-caxis_range 0 caxis_range]);
    % Get axis handle
    ax = gca;
    % Set where ticks will be
    ax.YTick = 1:n_class;
    % Set TickLabels;
    ax.YTickLabel = {'1','2','3','4'};
    xlabel('mrna', 'Color', 'k', 'FontSize',14);
    ylabel('Response class', 'Color', 'k', 'FontSize',14);
    yL.FontSize = 20; xL.FontSize = 20;
    %title('Proteome canonical weights','Color','k', 'FontSize',20)

    %caxis_range = 0.9;
    colormap(jet);
    subplot(3, 1, 2); imagesc(V1_mean', [-caxis_range caxis_range]);
    colorbar('Ticks', [-caxis_range 0 caxis_range]);
    % Get axis handle
    ax = gca;
    % Set where ticks will be
    ax.YTick = 1:n_class;
    % Set TickLabels;
    ax.YTickLabel = {'1','2','3','4'};
    xlabel('microRNA', 'Color', 'k', 'FontSize',14);
    ylabel('Response class', 'Color', 'k', 'FontSize',14);
    yL.FontSize = 20; xL.FontSize = 20;
    %title('Metabolome canonical weights','Color','k', 'FontSize',20)

    %caxis_range = 0.9;
    colormap(jet);
    subplot(3, 1, 3); imagesc(V2_mean', [-caxis_range caxis_range]);
    colorbar('Ticks', [-caxis_range 0 caxis_range]);
    % Get axis handle
    ax = gca;
    % Set where ticks will be
    ax.YTick = 1:n_class;
    % Set TickLabels;
    ax.YTickLabel = {'1','2','3','4'};
    xlabel('methylation', 'Color', 'k', 'FontSize',14);
    ylabel('Response class', 'Color', 'k', 'FontSize',14);
    yL.FontSize = 20; xL.FontSize = 20;

   

    
    