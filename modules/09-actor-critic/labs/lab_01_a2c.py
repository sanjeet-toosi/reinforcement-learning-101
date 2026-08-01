"""Lab 01 — A2C-style advantage actor–critic pieces (CartPole).

Implement:
  - ActorCritic net (or separate actor/critic)
  - td_advantage / n-step targets
  - a2c_loss (policy + value - entropy)
  - short train stub

Run:  python labs/lab_01_a2c.py
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ActorCritic(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (logits, value) with value shape (batch,)."""
        raise NotImplementedError


def td_advantages(
    rewards: torch.Tensor,
    values: torch.Tensor,
    next_values: torch.Tensor,
    terminated: torch.Tensor,
    gamma: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (advantages, value_targets).

    δ = r + γ V' (1 - terminated) - V
    """
    raise NotImplementedError


def a2c_loss(
    logits: torch.Tensor,
    actions: torch.Tensor,
    advantages: torch.Tensor,
    values: torch.Tensor,
    value_targets: torch.Tensor,
    entropy_coef: float = 0.01,
    value_coef: float = 0.5,
) -> torch.Tensor:
    """Total loss to minimize."""
    raise NotImplementedError


def train_a2c_cartpole(episodes: int = 300, seed: int = 0) -> list[float]:
    raise NotImplementedError


if __name__ == "__main__":
    train_a2c_cartpole(episodes=2)
