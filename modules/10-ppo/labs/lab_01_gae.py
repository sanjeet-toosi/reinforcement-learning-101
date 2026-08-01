"""Lab 01 — Generalized Advantage Estimation.

Implement `compute_gae` and verify against a hand-worked toy trajectory.

Run:  python labs/lab_01_gae.py
"""

from __future__ import annotations

import torch


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    gamma: float,
    lam: float,
    next_value: float = 0.0,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute GAE advantages and returns.

    Args:
        rewards: (T,) r_0 … r_{T-1}
        values: (T,) V(s_0) … V(s_{T-1})
        dones: (T,) 1.0 if episode ended after this step (no bootstrap across)
        gamma, lam: discount and GAE λ
        next_value: V(s_T) bootstrap (0 if final state terminal)

    Returns:
        advantages (T,), returns (T,) where returns = advantages + values
    """
    raise NotImplementedError


def _hand_check() -> None:
    """Tiny trajectory for debugging once implemented.

    rewards = [1, 1, 1], values = [0, 0, 0], dones = [0, 0, 1]
    gamma = 1.0, lam = 1.0, next_value = 0
    → δ = [1, 1, 1], Â = [3, 2, 1] when γ=λ=1 and terminal at end.
    """
    rewards = torch.tensor([1.0, 1.0, 1.0])
    values = torch.tensor([0.0, 0.0, 0.0])
    dones = torch.tensor([0.0, 0.0, 1.0])
    adv, ret = compute_gae(rewards, values, dones, gamma=1.0, lam=1.0, next_value=0.0)
    assert torch.allclose(adv, torch.tensor([3.0, 2.0, 1.0])), adv
    assert torch.allclose(ret, adv + values), ret
    print("hand check passed:", adv.tolist())


if __name__ == "__main__":
    _hand_check()
