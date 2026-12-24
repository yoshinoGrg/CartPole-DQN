import random
import math
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from network import DQN
from replay_buffer import ReplayBuffer
from config import *


class DQNAgent:

    def __init__(self):

        self.device = DEVICE

        # Online and target networks
        self.policy_net = DQN(
            STATE_DIM, ACTION_DIM
        ).to(self.device)

        self.target_net = DQN(
            STATE_DIM, ACTION_DIM
        ).to(self.device)

        self.target_net.load_state_dict(
            self.policy_net.state_dict()
        )

        self.target_net.eval()
        self.target_net.requires_grad_(False)

        # Optimizer and loss function
        self.optimizer = optim.Adam(
            self.policy_net.parameters(),
            lr=LEARNING_RATE
        )

        self.loss_fn = nn.SmoothL1Loss()

        # Experience replay
        self.memory = ReplayBuffer(BUFFER_SIZE)

        self.steps = 0
        self.epsilon = EPSILON_START

    def select_action(self, state, training=True):

        if training:

            self.epsilon = EPSILON_END + (
                EPSILON_START - EPSILON_END
            ) * math.exp(
                -self.steps / EPSILON_DECAY
            )

            self.steps += 1

            # Exploration
            if random.random() < self.epsilon:
                return random.randrange(ACTION_DIM)

        # Exploitation
        state = torch.as_tensor(
            state,
            dtype=torch.float32,
            device=self.device
        ).unsqueeze(0)

        with torch.no_grad():
            q_values = self.policy_net(state)

        return q_values.argmax(dim=1).item()

    def learn(self):

        if len(self.memory) < BATCH_SIZE:
            return None

        batch = self.memory.sample(BATCH_SIZE)

        states, actions, rewards, next_states, dones = zip(*batch)

        states = torch.as_tensor(
            np.array(states),
            dtype=torch.float32,
            device=self.device
        )

        actions = torch.as_tensor(
            actions,
            dtype=torch.long,
            device=self.device
        ).unsqueeze(1)

        rewards = torch.as_tensor(
            rewards,
            dtype=torch.float32,
            device=self.device
        )

        next_states = torch.as_tensor(
            np.array(next_states),
            dtype=torch.float32,
            device=self.device
        )

        dones = torch.as_tensor(
            dones,
            dtype=torch.float32,
            device=self.device
        )

        # Current Q-values
        current_q = self.policy_net(states).gather(
            1, actions
        ).squeeze(1)

        # Bellman target
        with torch.no_grad():

            next_q = self.target_net(
                next_states
            ).max(dim=1).values

            target_q = rewards + (
                GAMMA * next_q * (1 - dones)
            )

        # Huber loss
        loss = self.loss_fn(
            current_q, target_q
        )

        # Backpropagation
        self.optimizer.zero_grad()
        loss.backward()

        # Prevent excessively large gradients
        nn.utils.clip_grad_norm_(
            self.policy_net.parameters(), 10.0
        )

        self.optimizer.step()

        # Synchronize target network
        if self.steps % TARGET_UPDATE == 0:

            self.target_net.load_state_dict(
                self.policy_net.state_dict()
            )

        return loss.item()
