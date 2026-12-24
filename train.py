import os
import csv
import time
import random

import gymnasium as gym
import numpy as np
import torch
import matplotlib.pyplot as plt

from collections import deque
from agent import DQNAgent
from config import *


# Reproducibility
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

os.makedirs("models", exist_ok=True)
os.makedirs("results", exist_ok=True)

env = gym.make(ENV_NAME)
agent = DQNAgent()

rewards = []
losses = []
average_rewards = []

validation_episodes = []
validation_rewards = []

recent_rewards = deque(maxlen=100)

best_validation = float("-inf")
successful_validations = 0

start_time = time.perf_counter()


def validate(agent, episodes=10):

    val_env = gym.make(ENV_NAME)
    scores = []

    for episode in range(episodes):

        state, _ = val_env.reset(
            seed=10000 + episode
        )

        total_reward = 0
        done = False

        while not done:

            action = agent.select_action(
                state, training=False
            )

            state, reward, terminated, truncated, _ = (
                val_env.step(action)
            )

            total_reward += reward
            done = terminated or truncated

        scores.append(total_reward)

    val_env.close()

    return float(np.mean(scores))


print("=" * 65)
print("CARTPOLE DQN TRAINING")
print("=" * 65)

print("Device:", DEVICE)
print("Maximum episodes:", EPISODES)


# Training loop
for episode in range(1, EPISODES + 1):

    state, _ = env.reset(seed=SEED + episode)

    total_reward = 0
    episode_losses = []

    done = False

    while not done:

        # Select action
        action = agent.select_action(state)

        # Environment interaction
        next_state, reward, terminated, truncated, _ = (
            env.step(action)
        )

        done = terminated or truncated

        # Store experience
        agent.memory.push(
            state,
            action,
            reward,
            next_state,
            terminated
        )

        # Train network
        loss = agent.learn()

        if loss is not None:
            episode_losses.append(loss)

        state = next_state
        total_reward += reward

    # Episode statistics
    rewards.append(total_reward)
    recent_rewards.append(total_reward)

    avg_reward = float(np.mean(recent_rewards))

    avg_loss = (
        float(np.mean(episode_losses))
        if episode_losses else float("nan")
    )

    losses.append(avg_loss)
    average_rewards.append(avg_reward)

    # Print training progress
    if episode % 10 == 0:

        print(
            f"Episode: {episode:4d} | "
            f"Reward: {total_reward:6.1f} | "
            f"Avg100: {avg_reward:7.2f} | "
            f"Epsilon: {agent.epsilon:.4f} | "
            f"Loss: {avg_loss:.5f}",
            flush=True
        )

    # Periodic validation
    if episode % 25 == 0:

        val_score = validate(agent)

        validation_episodes.append(episode)
        validation_rewards.append(val_score)

        print(
            f"Validation reward: {val_score:.2f}",
            flush=True
        )

        # Save best performing model
        if val_score > best_validation:

            best_validation = val_score

            torch.save(
                agent.policy_net.state_dict(),
                "models/best_dqn.pth"
            )

            print("Best model saved!")

        # Early stopping
        if val_score >= 475:

            successful_validations += 1

        else:

            successful_validations = 0

        if successful_validations >= 3:

            print("Validation target achieved!")
            break


# Save final model
torch.save(
    agent.policy_net.state_dict(),
    "models/final_dqn.pth"
)

env.close()

elapsed = time.perf_counter() - start_time


# Save training statistics
with open(
    "results/training_metrics.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "episode",
        "reward",
        "average_reward",
        "loss"
    ])

    for index in range(len(rewards)):

        writer.writerow([
            index + 1,
            rewards[index],
            average_rewards[index],
            losses[index]
        ])


# Save validation statistics
with open(
    "results/validation_metrics.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "episode",
        "validation_reward"
    ])

    writer.writerows(
        zip(validation_episodes, validation_rewards)
    )


# Plot learning curves
plt.figure(figsize=(12, 6))

plt.plot(
    range(1, len(rewards) + 1),
    rewards,
    alpha=0.35,
    label="Episode reward"
)

plt.plot(
    range(1, len(average_rewards) + 1),
    average_rewards,
    linewidth=2,
    label="Rolling average (100)"
)

plt.plot(
    validation_episodes,
    validation_rewards,
    marker="o",
    label="Validation reward"
)

plt.axhline(
    475,
    color="red",
    linestyle="--",
    label="Validation target"
)

plt.xlabel("Episode")
plt.ylabel("Reward")
plt.title("CartPole DQN — Learning Curve")
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/training_curve.png",
    dpi=200
)

plt.close()


# Training summary
print("\n" + "=" * 65)
print("TRAINING COMPLETE")
print("=" * 65)

print("Episodes trained:", len(rewards))
print("Best training reward:", max(rewards))
print("Best validation reward:", best_validation)
print("Final average reward:", average_rewards[-1])
print("Training time:", round(elapsed, 2), "seconds")

print("Models saved in models/")
print("Metrics saved in results/")

