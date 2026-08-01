"""
Lab 01 — Iterative policy evaluation.

Implement policy_evaluation(P, R, pi, gamma, theta=1e-6) -> V

Contract:
- P: (n_s, n_a, n_s), R: (n_s, n_a), pi: (n_s, n_a)
- Synchronous updates (backup from a copied V)
- Stop when max |V_new - V_old| < theta
- Return V shape (n_s,)

Optional helper: build a tiny hard-coded MDP inside _smoke_test to verify.

Stack: NumPy only.
"""

from __future__ import annotations

import numpy as np


def policy_evaluation(
    P: np.ndarray,
    R: np.ndarray,
    pi: np.ndarray,
    gamma: float,
    theta: float = 1e-6,
    max_iters: int = 10_000,
) -> np.ndarray:
    """Iterative policy evaluation. See theory/03_policy_evaluation.md."""
    raise NotImplementedError("Implement synchronous iterative PE.")


def _smoke_test() -> None:
    # 2-state episodic toy:
    # s0 --a0--> s1 with reward +1; s1 terminal absorbing reward 0
    n_s, n_a = 2, 1
    P = np.zeros((n_s, n_a, n_s))
    R = np.zeros((n_s, n_a))
    P[0, 0, 1] = 1.0
    R[0, 0] = 1.0
    P[1, 0, 1] = 1.0
    R[1, 0] = 0.0
    pi = np.ones((n_s, n_a))
    gamma = 0.9
    print("Implement policy_evaluation; expect V≈[1.0, 0.0] for this toy.")
    # V = policy_evaluation(P, R, pi, gamma)
    # assert np.allclose(V, [1.0, 0.0], atol=1e-4)


if __name__ == "__main__":
    _smoke_test()
