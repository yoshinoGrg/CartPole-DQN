# CartPole-DQN — Deep Reinforcement Learning

A Deep Q-Network implemented from scratch using PyTorch and Gymnasium to solve the CartPole-v1 reinforcement learning environment.

## Features

- Deep Q-Network (DQN)
- Experience replay buffer
- Target network synchronization
- Epsilon-greedy exploration
- Huber loss and Adam optimization
- Gradient clipping
- CUDA acceleration
- Best-model checkpointing
- Independent evaluation on 100 episode seeds
- Random-policy baseline comparison

## Neural Network Architecture

Input (4) → Hidden (128) → Hidden (128) → Output (2)

Trainable parameters: 17,410

## Experimental Results

| Model | Mean Reward | Standard Deviation | Success Rate |
|---|---:|---:|---:|
| Random Agent | 21.76 | 12.12 | 0% |
| Best DQN | 500.00 | 0.00 | 100% |
| Final DQN | 123.65 | 11.46 | 0% |

Success is defined as an episode reward of at least 475.

The best DQN checkpoint achieved the maximum reward in all 100 independent evaluation episodes, yielding approximately 22.98 times the mean reward of the random agent.

## Training Configuration

- Maximum training episodes: 1,000
- Learning rate: 0.001
- Discount factor: 0.99
- Batch size: 64
- Replay buffer capacity: 50,000
- Training time: 306.01 seconds
- Training seed: 42

## Hardware and Software

- AMD Ryzen 7 5800HS
- NVIDIA RTX 3050 Laptop GPU
- Fedora Linux
- PyTorch 2.11.0
- CUDA 12.8
- Gymnasium 1.4.0

## Getting Started

Install PyTorch for your platform, then install the remaining dependencies using `pip install -r requirements.txt`.

Train the model using `python train.py`.

Evaluate the checkpoints using `python evaluate.py`.

## Visualizations

![Training Curve](results/training_curve.png)

![Evaluation Comparison](results/evaluation_comparison.png)

## Limitations

The final checkpoint underperformed the best checkpoint, indicating instability during training. Results are based on one training run and do not establish reliability across different training seeds.

## Future Scope

- Double DQN
- Dueling DQN
- Prioritized experience replay
- Multi-seed statistical evaluation
- CPU versus GPU performance benchmarking

## Author

Suraj Gurung — B.Tech Computer Science & Engineering, Uttaranchal University.
