"""
Homework: policy iteration.

Implement:
  1) policy_evaluation(...)  — you may copy from the lab
  2) policy_improvement(P, R, V, gamma) -> pi_det (n_s,)
  3) policy_iteration(P, R, gamma, theta=1e-8) -> (V, pi_det)

Stop when the greedy policy is unchanged.

Stack: NumPy only.
"""

from __future__ import annotations

import numpy as np


def policy_evaluation(
    P: np.ndarray,
    R: np.ndarray,
    pi: np.ndarray,
    gamma: float,
    theta: float = 1e-8,
    max_iters: int = 10_000,
) -> np.ndarray:
    raise NotImplementedError


def policy_improvement(
    P: np.ndarray,
    R: np.ndarray,
    V: np.ndarray,
    gamma: float,
) -> np.ndarray:
    """Return deterministic greedy policy as shape (n_s,) int."""
    raise NotImplementedError


def policy_iteration(
    P: np.ndarray,
    R: np.ndarray,
    gamma: float,
    theta: float = 1e-8,
    max_outer: int = 1000,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Full policy iteration.

    Initialize with a uniform stochastic pi for evaluation, or a random
    deterministic policy — document your choice in a comment.
    """
    raise NotImplementedError


def _smoke_test() -> None:
    print("Implement PI; verify agreement with value_iteration on Gridworld.")


if __name__ == "__main__":
    _smoke_test()
