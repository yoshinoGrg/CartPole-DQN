import csv
import json
import os

import gymnasium as gym
import numpy as np
import torch
import matplotlib.pyplot as plt

from network import DQN
from config import *

N_EPISODES = 100
TEST_SEED = 20000

os.makedirs("results", exist_ok=True)


def load_model(path):

    model = DQN(
        STATE_DIM,
        ACTION_DIM
    ).to(DEVICE)

    model.load_state_dict(
        torch.load(
            path,
            map_location=DEVICE,
            weights_only=True
        )
    )

    model.eval()

    return model


def evaluate(model=None):

    env = gym.make(ENV_NAME)
    scores = []

    for episode in range(N_EPISODES):

        seed = TEST_SEED + episode

        state, _ = env.reset(seed=seed)
        env.action_space.seed(seed)

        total_reward = 0
        done = False

        while not done:

            if model is None:

                action = env.action_space.sample()

            else:

                state_tensor = torch.as_tensor(
                    state,
                    dtype=torch.float32,
                    device=DEVICE
                ).unsqueeze(0)

                with torch.inference_mode():

                    action = model(
                        state_tensor
                    ).argmax(dim=1).item()

            state, reward, terminated, truncated, _ = (
                env.step(action)
            )

            total_reward += reward

            done = terminated or truncated

        scores.append(total_reward)

        if (episode + 1) % 20 == 0:

            print(
                f"Completed: {episode + 1}/{N_EPISODES}"
            )

    env.close()

    return np.array(scores)


def summarize(scores):

    return {
        "episodes": len(scores),
        "mean_reward": float(np.mean(scores)),
        "std_reward": float(np.std(scores, ddof=1)),
        "median_reward": float(np.median(scores)),
        "min_reward": float(np.min(scores)),
        "max_reward": float(np.max(scores)),
        "success_rate": float(
            np.mean(scores >= 475) * 100
        ),
        "perfect_rate": float(
            np.mean(scores == 500) * 100
        )
    }


print("=" * 60)
print("INDEPENDENT DQN EVALUATION")
print("=" * 60)

print("\nEvaluating random agent...")

random_scores = evaluate()

print("\nEvaluating best DQN model...")

best_model = load_model("models/best_dqn.pth")
best_scores = evaluate(best_model)

print("\nEvaluating final DQN model...")

final_model = load_model("models/final_dqn.pth")
final_scores = evaluate(final_model)


all_scores = {
    "Random Agent": random_scores,
    "Best DQN": best_scores,
    "Final DQN": final_scores
}

results = {}


for name, scores in all_scores.items():

    metrics = summarize(scores)
    results[name] = metrics

    print("\n" + "=" * 60)
    print(name)
    print("=" * 60)

    for key, value in metrics.items():

        print(f"{key}: {value:.2f}")


# Save evaluation metrics

with open(
    "results/evaluation_metrics.json", "w"
) as file:

    json.dump(results, file, indent=4)


# Save individual episode rewards

with open(
    "results/evaluation_scores.csv",
    "w",
    newline=""
) as file:

    writer = csv.writer(file)

    writer.writerow([
        "episode",
        "random_reward",
        "best_dqn_reward",
        "final_dqn_reward"
    ])

    for i in range(N_EPISODES):

        writer.writerow([
            i + 1,
            random_scores[i],
            best_scores[i],
            final_scores[i]
        ])


# Visualization

plt.figure(figsize=(12, 6))

plt.boxplot(
    [random_scores, best_scores, final_scores],
    tick_labels=[
        "Random",
        "Best DQN",
        "Final DQN"
    ]
)

plt.ylabel("Episode Reward")
plt.title("Independent Evaluation: 100 Episodes")
plt.axhline(
    475,
    color="red",
    linestyle="--",
    label="Success threshold"
)

plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()

plt.savefig(
    "results/evaluation_comparison.png",
    dpi=200
)

plt.close()

print("\nEvaluation complete.")
print("Results saved in results/")
