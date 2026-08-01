"""Homework — Joint actor–critic training on CartPole-v1.

Train until solve (or clear learning curve). Log return, entropy, value loss.
Optional: shared trunk vs separate nets ablation in comments / plots.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class Actor(nn.Module):
    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


class Critic(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = 128) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError


def compute_gae_or_td(
    rewards: list[float],
    values: list[float],
    dones: list[bool],
    gamma: float,
    bootstrap_value: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return (advantages, returns). Use TD(0) or n-step/GAE — document choice."""
    raise NotImplementedError


def train(
    env_id: str = "CartPole-v1",
    total_episodes: int = 1000,
    gamma: float = 0.99,
    lr: float = 3e-3,
    seed: int = 0,
) -> list[float]:
    raise NotImplementedError


if __name__ == "__main__":
    train(total_episodes=3)
