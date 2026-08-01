"""Homework: Full DQN on Gymnasium CartPole-v1.

Implement:
  - QNetwork (MLP)
  - ReplayBuffer (or import from labs once done)
  - TD loss with target network
  - ε-greedy acting + training loop + target sync
  - evaluate() under greedy policy

Stack: PyTorch + Gymnasium + NumPy.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn


class QNetwork(nn.Module):
    """MLP mapping observations → action values."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128) -> None:
        super().__init__()
        # TODO: define layers (e.g. Linear-ReLU-Linear-ReLU-Linear)
        raise NotImplementedError

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Return Q-values with shape (batch, n_actions)."""
        # TODO
        raise NotImplementedError


class ReplayBuffer:
    """Circular replay buffer. Same contract as labs/lab_01_replay_buffer.py."""

    def __init__(self, capacity: int, obs_shape: tuple[int, ...]) -> None:
        # TODO
        raise NotImplementedError

    def add(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        # TODO
        raise NotImplementedError

    def sample(self, batch_size: int) -> tuple[np.ndarray, ...]:
        # TODO
        raise NotImplementedError

    def __len__(self) -> int:
        # TODO
        raise NotImplementedError


@dataclass
class DQNConfig:
    gamma: float = 0.99
    lr: float = 1e-3
    batch_size: int = 64
    capacity: int = 50_000
    warmup: int = 1_000
    sync_every: int = 250
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay_steps: int = 20_000
    max_episodes: int = 600
    seed: int = 0


def epsilon_by_step(step: int, cfg: DQNConfig) -> float:
    """Linear anneal from epsilon_start to epsilon_end over epsilon_decay_steps."""
    # TODO
    raise NotImplementedError


def select_action(
    net: QNetwork,
    obs: np.ndarray,
    epsilon: float,
    n_actions: int,
    device: torch.device,
    rng: np.random.Generator,
) -> int:
    """ε-greedy action selection."""
    # TODO
    raise NotImplementedError


def compute_td_loss(
    online: QNetwork,
    target: QNetwork,
    batch: tuple[np.ndarray, ...],
    gamma: float,
    device: torch.device,
) -> torch.Tensor:
    """MSE (or Huber) TD loss with detached target network bootstrap.

    batch: (obs, actions, rewards, next_obs, dones) as numpy arrays.
    dones: 1.0 if terminated (no bootstrap), else 0.0.
    """
    # TODO:
    # - tensors on device
    # - q_sa = online(obs).gather(...)
    # - with no_grad: y = r + gamma * (1-d) * target(next).max(dim=1).values
    # - return loss
    raise NotImplementedError


def sync_target(online: QNetwork, target: QNetwork) -> None:
    """Hard sync: θ⁻ ← θ."""
    # TODO
    raise NotImplementedError


@torch.no_grad()
def evaluate(env, net: QNetwork, device: torch.device, n_episodes: int = 10) -> float:
    """Mean episodic return with greedy actions (ε=0)."""
    # TODO
    raise NotImplementedError


def train(cfg: DQNConfig | None = None) -> list[float]:
    """Train DQN on CartPole-v1. Returns list of training episode returns."""
    # TODO:
    # - make env, seed, device
    # - online + target nets, optimizer, buffer
    # - loop episodes/steps: act, store (done=terminated), learn, sync, anneal ε
    # - optionally print eval every k episodes
    raise NotImplementedError


if __name__ == "__main__":
    # returns = train(DQNConfig())
    # print("last 20 mean train return", float(np.mean(returns[-20:])))
    print("Implement DQN pieces, then train() on CartPole-v1.")
