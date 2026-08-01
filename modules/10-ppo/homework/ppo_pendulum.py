"""Homework — Clipped PPO on Pendulum-v1 (no MuJoCo).

Stubs to implement:
  - Actor (Gaussian policy): mean (and log_std)
  - Critic: V(s)
  - compute_gae
  - clipped_surrogate_loss
  - train loop (rollout → GAE → K epochs / minibatches)

Tips:
  - Store old_logprobs at collection time (.detach())
  - ratio = exp(new_logp - old_logp)
  - Normalize advantages over the rollout
  - See theory/06_common_ppo_bugs.md
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn as nn


@dataclass
class PPOConfig:
    env_id: str = "Pendulum-v1"
    gamma: float = 0.99
    gae_lambda: float = 0.95
    clip_eps: float = 0.2
    lr: float = 3e-4
    rollout_steps: int = 1024
    num_epochs: int = 10
    minibatch_size: int = 64
    value_coef: float = 0.5
    entropy_coef: float = 0.0
    max_grad_norm: float = 0.5
    total_iters: int = 250
    seed: int = 0


class Actor(nn.Module):
    """Gaussian policy for Box(1,) torque."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 64) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Return (mean, log_std) broadcastable to actions."""
        raise NotImplementedError

    def log_prob(self, obs: torch.Tensor, actions: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def entropy(self, obs: torch.Tensor) -> torch.Tensor:
        raise NotImplementedError

    def act(self, obs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Sample action and return (action, log_prob)."""
        raise NotImplementedError


class Critic(nn.Module):
    def __init__(self, obs_dim: int, hidden: int = 64) -> None:
        super().__init__()
        raise NotImplementedError

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """V(s), shape (batch,)."""
        raise NotImplementedError


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
    lam: float,
    next_value: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    raise NotImplementedError


def clipped_surrogate_loss(
    new_logp: torch.Tensor,
    old_logp: torch.Tensor,
    advantages: torch.Tensor,
    clip_eps: float,
) -> torch.Tensor:
    """Return minimize-able policy loss = -mean(min(rA, clip(r)A))."""
    raise NotImplementedError


def train(cfg: PPOConfig | None = None) -> list[float]:
    """Full PPO training; return eval or episodic return history."""
    raise NotImplementedError


if __name__ == "__main__":
    train(PPOConfig(total_iters=1, rollout_steps=64, num_epochs=1))
