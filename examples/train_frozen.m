env = GymEnv("FrozenLake-v1","is_slippery",false,"render_mode","human");

obsInfo = getObservationInfo(env);
actInfo = getActionInfo(env);


statePath = [
    featureInputLayer(prod(obsInfo.Dimension),'Normalization','none','Name','state')
    fullyConnectedLayer(24,'Name','fc1')
    reluLayer('Name','relu1')
    fullyConnectedLayer(24,'Name','fc2')
    reluLayer('Name','relu2')
    fullyConnectedLayer(numel(actInfo.Elements),'Name','out')];

criticOpts = rlRepresentationOptions(...
    'LearnRate',1e-3,...
    'GradientThreshold',1);

critic = rlQValueRepresentation(statePath, obsInfo, actInfo, ...
    'Observation',{'state'}, criticOpts);

agentOpts = rlDQNAgentOptions(...
    'SampleTime',1,...
    'UseDoubleDQN',true,...
    'TargetSmoothFactor',1e-3,...
    'TargetUpdateFrequency',4,...
    'ExperienceBufferLength',1e5,...
    'MiniBatchSize',64);

agentOpts.EpsilonGreedyExploration.Epsilon = 1.0;      
agentOpts.EpsilonGreedyExploration.EpsilonDecay = 0.995; 
agentOpts.EpsilonGreedyExploration.EpsilonMin = 0.1;   

agent = rlDQNAgent(critic, agentOpts);

maxEpisodes = 2000;
maxStepsPerEpisode = 100;
scoreWindow = 100;

trainOpts = rlTrainingOptions(...
    'MaxEpisodes', maxEpisodes, ...
    'MaxStepsPerEpisode', maxStepsPerEpisode, ...
    'Verbose', false, ...
    'Plots', 'training-progress', ...
    'StopTrainingCriteria', 'AverageReward', ...
    'StopTrainingValue', 0.78, ...
    'ScoreAveragingWindowLength', scoreWindow);


rng('shuffle');  
trainingStats = train(agent, env, trainOpts);

save("frozen_model.mat", "agent");
close(env);