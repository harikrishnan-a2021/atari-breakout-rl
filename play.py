import gymnasium as gym
import ale_py
from stable_baselines3 import DQN
from stable_baselines3.common.atari_wrappers import AtariWrapper

# Create environment with rendering
env = gym.make("ALE/Breakout-v5", render_mode="human")
env = AtariWrapper(env)

# Load trained model
model = DQN.load("dqn_breakout_test")

obs, info = env.reset()

while True:
    action, _ = model.predict(obs, deterministic=True)
    obs, reward, terminated, truncated, info = env.step(action)

    if terminated or truncated:
        obs, info = env.reset()

