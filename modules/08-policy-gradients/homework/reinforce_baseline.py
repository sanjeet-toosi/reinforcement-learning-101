"""Homework — REINFORCE with a learned baseline (value network).

Implement:
  - ValueNetwork
  - policy + value losses with advantage = G_t - V(s_t)
  - train loop on CartPole-v1

Compare variance / learning speed vs vanilla REINFORCE (lab).
"""

from __future__ import annotations

from typing import List

import torch
import torch.nn as nn


class PolicyNetwork(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class ValueNetwork(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = 128) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Return V(s) with shape (batch,) or (batch, 1)."""
        raise NotImplementedError


def compute_returns(rewards: List[float], gamma: float) -> torch.Tensor:
    raise NotImplementedError


def reinforce_baseline_loss(
    log_probs: torch.Tensor,
    values: torch.Tensor,
    returns: torch.Tensor,
    value_coef: float = 0.5,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return (total_loss, policy_loss, value_loss).

    Advantages must not backprop into the policy through V (detach V for adv).
    """
    raise NotImplementedError


def train_reinforce_baseline(
    env_id: str = "CartPole-v1",
    episodes: int = 800,
    gamma: float = 0.99,
    lr: float = 3e-3,
    seed: int = 0,
) -> list[float]:
    raise NotImplementedError


if __name__ == "__main__":
    train_reinforce_baseline(episodes=3)
