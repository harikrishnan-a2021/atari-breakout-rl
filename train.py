import gymnasium as gym
import ale_py
from stable_baselines3 import DQN
from stable_baselines3.common.atari_wrappers import AtariWrapper

# 1. Create environment
env = gym.make("ALE/Breakout-v5")
env = AtariWrapper(env)

# 2. Create DQN model
model = DQN(
    policy="CnnPolicy",        # CNN for images
    env=env,
    learning_rate=1e-4,        # Small, stable learning
    buffer_size=100_000,        # Replay memory
    learning_starts=20_000,    # Start learning after buffer fills
    batch_size=32,
    gamma=0.99,                # Discount factor
    train_freq=4,              # Train every 4 steps
    target_update_interval=10_000,
    exploration_fraction=0.3,  # 30% of time exploring
    exploration_final_eps=0.05,
    verbose=1,
)

# 3. Train
try:
    model.learn(total_timesteps=400_000)
except KeyboardInterrupt:
    print("Training interrupted. Saving model...")

# 4. Save model
model.save("dqn_breakout_test")

env.close()

