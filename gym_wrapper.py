import gymnasium as gym
import numpy as np

class GymWrapper:
    def __init__(self, env_name,**kwargs):
        self.env = gym.make(env_name,**kwargs)
        self.is_action_discrete = self.is_space_discrete("action")

    def reset(self):
        self.obs, _ = self.env.reset()
        return self.obs

    def step(self, action):
        if self.is_action_discrete:  
            action = int(action)
        else:  
            action = np.array(action, dtype=np.float32)
            if action.ndim == 0:  
                action = np.array([action], dtype=np.float32)
            elif action.ndim > 1:  
                action = action.flatten()
        
        obs, reward, terminated, truncated, _ = self.env.step(action)
        done = terminated or truncated
        self.obs = obs
        return obs, float(reward), bool(done),action

    def render(self):
        return self.env.render()
        
    def close(self):
        self.env.close()
    
    def is_space_discrete(self,space_type):
        if(space_type == "action"):
            return isinstance(self.env.action_space,gym.spaces.Discrete)
        else:
            return isinstance(self.env.observation_space,gym.spaces.Discrete)
    
    def get_space(self,space_type):
        if(space_type == "action"):
            return self.env.action_space
        else:
            return self.env.observation_space



