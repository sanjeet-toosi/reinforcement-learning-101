"""Lab 01 — Vanilla REINFORCE on CartPole-v1.

Implement:
  - PolicyNetwork (categorical over discrete actions)
  - compute_returns (discounted reward-to-go)
  - reinforce_loss
  - train_reinforce loop

Run:  python labs/lab_01_reinforce.py
"""

from __future__ import annotations

from typing import List

import gymnasium as gym
import torch
import torch.nn as nn
from torch.distributions import Categorical


class PolicyNetwork(nn.Module):
    """MLP: obs -> logits over actions."""

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128) -> None:
        super().__init__()
        # TODO: Linear-ReLU-Linear (or deeper)
        raise NotImplementedError

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def action_and_log_prob(self, obs: torch.Tensor) -> tuple[int, torch.Tensor]:
        """Sample action and return (action_int, log_prob scalar)."""
        raise NotImplementedError


def compute_returns(rewards: List[float], gamma: float) -> torch.Tensor:
    """Discounted returns G_t for each step (reward-to-go). Shape: (T,)."""
    raise NotImplementedError


def reinforce_loss(log_probs: torch.Tensor, returns: torch.Tensor) -> torch.Tensor:
    """REINFORCE loss = -mean(log_prob * returns). Detach returns if needed."""
    raise NotImplementedError


def train_reinforce(
    env_id: str = "CartPole-v1",
    episodes: int = 500,
    gamma: float = 0.99,
    lr: float = 3e-3,
    seed: int = 0,
) -> list[float]:
    """Train REINFORCE; return list of episode returns."""
    raise NotImplementedError


if __name__ == "__main__":
    returns = train_reinforce(episodes=5)  # smoke: replace with full run when implemented
    print("episodes logged:", len(returns))
