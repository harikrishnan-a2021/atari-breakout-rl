import gymnasium as gym
import ale_py
from stable_baselines3.common.atari_wrappers import AtariWrapper

env = gym.make("ALE/Breakout-v5")
env = AtariWrapper(env)

obs, info = env.reset()

print("Observation shape:", obs.shape)
print("Observation dtype:", obs.dtype)

env.close()

