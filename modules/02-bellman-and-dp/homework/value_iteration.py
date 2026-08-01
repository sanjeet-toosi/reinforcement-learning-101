"""
Homework: value iteration.

Implement:
  value_iteration(P, R, gamma, theta=1e-8) -> (V, pi_det)
    V: (n_s,), pi_det: (n_s,) int greedy policy

Use synchronous T* backups. Extract pi from the final Q.

Bonus: accept an optional terminal_mask: (n_s,) bool to force V[t]=0.

Stack: NumPy only. You may import Gridworld from Module 01 lab if completed.
"""

from __future__ import annotations

import numpy as np


def value_iteration(
    P: np.ndarray,
    R: np.ndarray,
    gamma: float,
    theta: float = 1e-8,
    max_iters: int = 10_000,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Value iteration.

    Returns
    -------
    V : np.ndarray, shape (n_s,)
    pi_det : np.ndarray, shape (n_s,), dtype int
    """
    raise NotImplementedError("Implement value iteration + greedy readout.")


def _smoke_test() -> None:
    print("Implement value_iteration and run it on your Gridworld P,R.")
    print("Compare V and pi against policy_iteration (other homework file).")


if __name__ == "__main__":
    _smoke_test()
