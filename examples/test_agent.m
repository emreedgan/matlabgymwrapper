
envName = "Acrobot-v1";
model = "acro.mat";


load(model,"agent");
testEnv = GymEnv(envName,"render_mode","human");

simOptions = rlSimulationOptions('MaxSteps', 500, 'NumSimulations', 5);
experience = sim(agent, testEnv, simOptions);

close(testEnv);
