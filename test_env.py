import gymnasium as gym
import torch

env = gym.make("CartPole-v1")

state, info = env.reset(seed=42)

device = torch.device(
    "cuda" if torch.cuda.is_available() else "cpu"
)

print("Device:", device)
print("Observation Space:", env.observation_space)
print("Action Space:", env.action_space)
print("Initial State:", state)

total_reward = 0

for step in range(500):
    action = env.action_space.sample()

    next_state, reward, terminated, truncated, info = env.step(action)

    total_reward += reward

    if terminated or truncated:
        break

print("Total Steps:", step + 1)
print("Total Reward:", total_reward)

env.close()

