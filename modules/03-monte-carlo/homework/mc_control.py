"""
Homework: Monte Carlo control.

Implement at least ONE of:
  A) mc_control_exploring_starts(P, R, gamma, num_episodes, rng, terminal_mask)
  B) mc_control_epsilon_soft(P, R, gamma, epsilon, num_episodes, rng, terminal_mask)

Each should return (Q, pi_det) with
  Q: (n_s, n_a), pi_det: (n_s,) greedy w.r.t. Q (for reporting)

Requirements:
- First-visit updates on state-action pairs
- Incremental means
- Document whether you greedify inside the episode loop or once per episode

Pass bar: on Gridworld, learned greedy policy reaches the goal faster in
expectation than a uniform random policy (estimate with ≥100 eval episodes).

Stack: NumPy only.
"""

from __future__ import annotations

import numpy as np


def mc_control_exploring_starts(
    P: np.ndarray,
    R: np.ndarray,
    gamma: float,
    num_episodes: int,
    rng: np.random.Generator,
    terminal_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Monte Carlo ES control.

    Returns
    -------
    Q : (n_s, n_a)
    pi_det : (n_s,) int
    """
    raise NotImplementedError("Implement MC exploring starts control.")


def mc_control_epsilon_soft(
    P: np.ndarray,
    R: np.ndarray,
    gamma: float,
    epsilon: float,
    num_episodes: int,
    rng: np.random.Generator,
    terminal_mask: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    On-policy MC control with ε-soft / ε-greedy behavior.

    Returns
    -------
    Q : (n_s, n_a)
    pi_det : (n_s,) int   # greedy readout for evaluation
    """
    raise NotImplementedError("Implement ε-soft MC control.")


def _smoke_test() -> None:
    print("Implement ES and/or ε-soft MC control on Gridworld.")
    print("Compare mean return of greedy(pi) vs random.")


if __name__ == "__main__":
    _smoke_test()
