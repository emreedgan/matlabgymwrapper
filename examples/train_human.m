env = GymEnv("Humanoid-v4","render_mode","human");

obsInfo = getObservationInfo(env);
actInfo = getActionInfo(env);

obsPath = [
    featureInputLayer(obsInfo.Dimension(1), "Normalization", "none", "Name", "observation")
    fullyConnectedLayer(64, "Name", "obsFC1")];

actionPath = [
    featureInputLayer(actInfo.Dimension(1), "Normalization", "none", "Name", "action")
    fullyConnectedLayer(64, "Name", "actFC1")];

commonPath = [
    additionLayer(2, "Name", "add")
    reluLayer("Name", "relu1")
    fullyConnectedLayer(64, "Name", "fc2")
    reluLayer("Name", "relu2")
    fullyConnectedLayer(32, "Name", "fc3")
    reluLayer("Name", "relu3")
    fullyConnectedLayer(1, "Name", "output")];

criticLG = layerGraph();
criticLG = addLayers(criticLG, obsPath);
criticLG = addLayers(criticLG, actionPath);
criticLG = addLayers(criticLG, commonPath);

criticLG = connectLayers(criticLG, "obsFC1", "add/in1");
criticLG = connectLayers(criticLG, "actFC1", "add/in2");

actorNetwork = [
    featureInputLayer(obsInfo.Dimension(1), "Normalization", "none", "Name", "observation")
    fullyConnectedLayer(64, "Name", "fc1")
    reluLayer("Name", "relu1")
    fullyConnectedLayer(64, "Name", "fc2")
    reluLayer("Name", "relu2")
    fullyConnectedLayer(32, "Name", "fc3")
    reluLayer("Name", "relu3")
    fullyConnectedLayer(actInfo.Dimension(1), "Name", "fc4")
    tanhLayer("Name", "tanh")
    scalingLayer("Name", "action", "Scale", actInfo.UpperLimit)];

actorLG = layerGraph(actorNetwork);

criticOptions = rlRepresentationOptions('LearnRate', 1e-3, 'GradientThreshold', 1);
critic = rlQValueRepresentation(criticLG, obsInfo, actInfo, ...
    'Observation', {'observation'}, ...
    'Action', {'action'}, ...
    criticOptions);

actorOptions = rlRepresentationOptions('LearnRate', 1e-4, 'GradientThreshold', 1);
actor = rlDeterministicActorRepresentation(actorLG, obsInfo, actInfo, ...
    'Observation', {'observation'}, ...
    'Action', {'action'}, ...
    actorOptions);

agentOptions = rlDDPGAgentOptions(...
    'SampleTime', 1, ...
    'TargetSmoothFactor', 1e-3, ...
    'ExperienceBufferLength', 1e6, ...
    'DiscountFactor', 0.99, ...
    'MiniBatchSize', 64);

agent = rlDDPGAgent(actor, critic, agentOptions);

trainOpts = rlTrainingOptions(...
    'MaxEpisodes', 500, ...
    'MaxStepsPerEpisode', 200, ...
    'Verbose', false, ...
    'Plots', 'training-progress', ...
    'StopTrainingCriteria', 'AverageReward', ...
    'StopTrainingValue', -200, ...
    'ScoreAveragingWindowLength', 10);

trainingStats = train(agent, env, trainOpts);
save("human_model.mat", "agent");
close(env);