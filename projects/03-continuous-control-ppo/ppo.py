"""
PPO (clipped surrogate + GAE) for continuous control.

Default env target: Gymnasium Pendulum-v1.
See: modules/10-ppo
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn


class ActorCritic(nn.Module):
    """Shared or separate trunks — your choice; document it."""

    def __init__(self, obs_dim: int, act_dim: int, hidden: int = 64) -> None:
        super().__init__()
        raise NotImplementedError("Define actor (Gaussian) and critic heads")

    def forward(self, obs: torch.Tensor):
        raise NotImplementedError

    def act(self, obs: torch.Tensor):
        """Sample action; return action, log_prob, value, entropy (as needed)."""
        raise NotImplementedError

    def evaluate_actions(self, obs: torch.Tensor, actions: torch.Tensor):
        """Return log_prob, entropy, values for PPO update."""
        raise NotImplementedError


def compute_gae(
    rewards: np.ndarray,
    values: np.ndarray,
    dones: np.ndarray,
    gamma: float = 0.99,
    lam: float = 0.95,
    last_value: float = 0.0,
) -> Tuple[np.ndarray, np.ndarray]:
    """Return (advantages, returns). Handle timeouts/truncation carefully."""
    raise NotImplementedError("Implement Generalized Advantage Estimation")


class PPO:
    def __init__(
        self,
        obs_dim: int,
        act_dim: int,
        clip_eps: float = 0.2,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        lr: float = 3e-4,
        ent_coef: float = 0.0,
        vf_coef: float = 0.5,
        device: Optional[str] = None,
    ) -> None:
        raise NotImplementedError("Wire ActorCritic + optimizer + hyperparams")

    def update(self, batch: Dict) -> Dict[str, float]:
        """PPO epochs over rollouts. Return metrics (loss, clipfrac, approx_kl, ...)."""
        raise NotImplementedError("Implement clipped policy + value (+ entropy) losses")
