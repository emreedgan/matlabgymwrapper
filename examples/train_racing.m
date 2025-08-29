env = GymEnv("CarRacing-v3");

obsInfo = getObservationInfo(env);
actInfo = getActionInfo(env);

numObs = obsInfo.Dimension; 
numAct = actInfo.Dimension(1);

commonPath = [
    imageInputLayer(numObs, 'Normalization', 'rescale-symmetric', 'Name', 'state')
    convolution2dLayer(3, 8, 'Stride', 2, 'Name', 'conv1')
    reluLayer('Name', 'relu1')
    convolution2dLayer(3, 16, 'Stride', 2, 'Name', 'conv2')
    reluLayer('Name', 'relu2')
    convolution2dLayer(3, 32, 'Stride', 2, 'Name', 'conv3')
    reluLayer('Name', 'relu3')
    fullyConnectedLayer(256, 'Name', 'fc_common')
    reluLayer('Name','relu_common')
];

actorPath = [
    fullyConnectedLayer(numAct, 'Name', 'fc_action')
    tanhLayer('Name','tanh') 
    scalingLayer('Name','action_scaled',... 
                 'Scale', (actInfo.UpperLimit-actInfo.LowerLimit)/2,...
                 'Bias', (actInfo.UpperLimit+actInfo.LowerLimit)/2)
];
actorNetwork = layerGraph(commonPath);
actorNetwork = addLayers(actorNetwork, actorPath);
actorNetwork = connectLayers(actorNetwork,'relu_common','fc_action');


statePath = commonPath; 
actionPath = [
    featureInputLayer(numAct, 'Normalization', 'none', 'Name', 'action')
    fullyConnectedLayer(256, 'Name', 'fc_action_critic')
];
concatPath = [
    concatenationLayer(1, 2, 'Name', 'concat')
    reluLayer('Name','relu_concat')
    fullyConnectedLayer(1, 'Name', 'q_value')
];
criticNetwork = layerGraph(statePath);
criticNetwork = addLayers(criticNetwork, actionPath);
criticNetwork = addLayers(criticNetwork, concatPath);
criticNetwork = connectLayers(criticNetwork, 'relu_common', 'concat/in1');
criticNetwork = connectLayers(criticNetwork, 'fc_action_critic', 'concat/in2');


actor = rlContinuousDeterministicActor(actorNetwork, obsInfo, actInfo);

critic = rlQValueFunction(criticNetwork, obsInfo, actInfo, ...
    'ObservationInputNames','state',...
    'ActionInputNames','action');

disp("Configuring DDPG agent...");
agentOpts = rlDDPGAgentOptions(...
    'SampleTime', env.Ts, ...
    'TargetSmoothFactor', 1e-3, ...
    'DiscountFactor', 0.99, ...
    'ExperienceBufferLength', 1e5, ...
    'MiniBatchSize', 128); 

agentOpts.NoiseOptions.Variance = 0.4;
agentOpts.NoiseOptions.VarianceDecayRate = 1e-5;

agentOpts.ActorOptimizerOptions.LearnRate = 1e-4;
agentOpts.ActorOptimizerOptions.GradientThreshold = 1;
agentOpts.CriticOptimizerOptions.LearnRate = 1e-3;
agentOpts.CriticOptimizerOptions.GradientThreshold = 1;
agentOpts.CriticOptimizerOptions.L2RegularizationFactor = 1e-4;

agent = rlDDPGAgent(actor, critic, agentOpts);


trainOpts = rlTrainingOptions(...
    'MaxEpisodes', 5000, ...
    'MaxStepsPerEpisode', 5, ...
    'ScoreAveragingWindowLength', 20, ...
    'Verbose', true, ...
    'Plots', 'training-progress', ...
    'StopTrainingCriteria', 'AverageReward', ...
    'StopTrainingValue', 800, ...
    'SaveAgentCriteria', 'EpisodeReward',...
    'SaveAgentValue', 850, ...
    'SaveAgentDirectory', "savedAgents"); 

trainingStats = train(agent, env, trainOpts);
close(env);


save("race.mat", "agent")
