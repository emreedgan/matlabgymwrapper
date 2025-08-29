classdef GymEnv < rl.env.MATLABEnvironment
    properties
        PyEnv
        isDone = false
        Ts = 1/50
    end
    
    methods
        function this = GymEnv(envname,varargin)
            if count(py.sys.path, pwd) == 0
                insert(py.sys.path, int32(0), pwd);
            end
            
            kwargs = parseArgs(varargin);
            
            pyEnv = py.gym_wrapper.GymWrapper(char(envname), pyargs(kwargs{:}));

            actionInfo = setInfo("action", pyEnv);
            observationInfo = setInfo("observation", pyEnv);


            this = this@rl.env.MATLABEnvironment(observationInfo, actionInfo);
            this.PyEnv = pyEnv;
        end

        
        function [observation, reward, isDone, loggedSignal] = step(this, action)
            stepResult = this.PyEnv.step(action);

            pyObs    = stepResult{1};
            pyReward = stepResult{2};
            pyDone   = stepResult{3};

            observation = double(pyObs);

            reward = double(pyReward);
            isDone = logical(pyDone);

            loggedSignal = [];
            this.isDone = isDone;
        end

        
        
        function initialObservation = reset(this)
            pyObs = this.PyEnv.reset();
            initialObservation = double(pyObs);
            this.isDone = false;
        end
   
        function close(this)
            this.PyEnv.close();
        end

    end
end

function info = setInfo(spaceType,pyEnv)
    space = pyEnv.get_space(spaceType);
    if pyEnv.is_space_discrete(spaceType)
        discreteSize = int64(py.int(space.n));
        discreteSpace = 0:discreteSize-1;
        info = rlFiniteSetSpec(discreteSpace);
    else
        
        numericShape = int64(py.list(space.shape));
        if isscalar(numericShape)  
             numericShape = [numericShape 1];  
        end
        
        lowerBound = reshape(double(space.low),numericShape);
        
        upperBound = reshape(double(space.high),numericShape);
        
        info = rlNumericSpec(numericShape,LowerLimit = lowerBound,UpperLimit=upperBound);
    end
end

function kwargs = parseArgs(varargs)
    kwargs = varargs;
    for i = 2:2:length(kwargs)
        val = kwargs{i};
        if islogical(val)
            kwargs{i} = py.bool(val);
        elseif isnumeric(val) && isscalar(val)
            if mod(val, 1) == 0
                kwargs{i} = py.int(val);
            else
                kwargs{i} = py.float(val);
            end
        elseif isstring(val) || ischar(val)
            kwargs{i} = char(val);
        elseif isnumeric(val) && ~isscalar(val)
            kwargs{i} = py.list(num2cell(val));
        elseif iscell(val)
            kwargs{i} = py.list(val);
        end
    end
end