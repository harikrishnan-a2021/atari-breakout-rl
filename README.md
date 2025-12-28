# Atari Breakout – Deep Q-Learning

This project trains a Deep Q-Network (DQN) agent to play Atari Breakout using Gymnasium and Stable-Baselines3.

## Key Concepts
- Atari preprocessing (grayscale, frame stacking)
- CNN-based DQN
- Exploration vs exploitation
- Replay buffer and target networks
- Practical RL debugging via reward curves and gameplay

## Results
- Training up to ~400k timesteps on CPU
- Agent learns to consistently track the ball
- ep_rew_mean improves from ~0.3 → ~2.9
- Visible improvement in gameplay behavior

## How to Run
```bash
pip install -r requirements.txt
python train.py
python play.py

