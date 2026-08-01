"""
DQN components for CartPole-v1.

See: modules/07-dqn
"""

from __future__ import annotations

from collections import deque
from typing import Deque, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


class QNetwork(nn.Module):
    """MLP Q(s, ·; θ) for CartPole (obs_dim=4, n_actions=2)."""

    def __init__(self, obs_dim: int = 4, n_actions: int = 2, hidden: int = 128) -> None:
        super().__init__()
        raise NotImplementedError("Define layers and forward()")

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class ReplayBuffer:
    def __init__(self, capacity: int = 50_000) -> None:
        self.capacity = capacity
        self.buffer: Deque = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done) -> None:
        raise NotImplementedError("Store one transition")

    def sample(self, batch_size: int):
        """Return batched tensors (or arrays) ready for the update."""
        raise NotImplementedError("Uniform sample of batch_size transitions")

    def __len__(self) -> int:
        return len(self.buffer)


class DQNAgent:
    def __init__(
        self,
        obs_dim: int = 4,
        n_actions: int = 2,
        gamma: float = 0.99,
        lr: float = 1e-3,
        device: Optional[str] = None,
    ) -> None:
        raise NotImplementedError("Create online/target nets, optimizer, buffer, ε schedule")

    def act(self, obs: np.ndarray, epsilon: float) -> int:
        raise NotImplementedError("ε-greedy action")

    def learn(self, batch_size: int = 64) -> Optional[float]:
        """One gradient step. Return loss scalar or None if buffer too small."""
        raise NotImplementedError("Compute TD target, loss, optimizer step")

    def update_target(self) -> None:
        raise NotImplementedError("Hard-copy or soft-update target network")
