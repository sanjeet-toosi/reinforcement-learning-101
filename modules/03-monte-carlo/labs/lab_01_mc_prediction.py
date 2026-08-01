"""
Lab 01 — First-visit Monte Carlo prediction.

Implement:
  1) generate_episode(P, R, pi, gamma, rng, s0=None) -> (states, actions, rewards)
       - pi: (n_s, n_a) stochastic
       - episode ends when we enter a terminal state (you choose a convention:
         pass terminal_mask: (n_s,) bool, or treat self-loop zero-reward as terminal)
  2) first_visit_mc_prediction(P, R, pi, gamma, num_episodes, rng, terminal_mask)
       -> V shape (n_s,)

Requirements:
- True first-visit (not last-visit): record first occurrence indices on a forward pass
- Incremental mean updates
- V[terminal] = 0

Stack: NumPy only. You may reuse discount_cumsum from Module 01 (copy or import).
"""

from __future__ import annotations

import numpy as np


def discount_cumsum(rewards: np.ndarray, gamma: float) -> np.ndarray:
    """Optional helper — same contract as Module 01 exercise."""
    raise NotImplementedError


def generate_episode(
    P: np.ndarray,
    R: np.ndarray,
    pi: np.ndarray,
    rng: np.random.Generator,
    terminal_mask: np.ndarray,
    s0: int | None = None,
    max_steps: int = 1000,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Roll out under pi until terminal or max_steps.

    Returns
    -------
    states : (T,) states S_0 … S_{T-1}  (non-terminal decisions)
    actions : (T,)
    rewards : (T,) R_1 … R_T
    """
    raise NotImplementedError


def first_visit_mc_prediction(
    P: np.ndarray,
    R: np.ndarray,
    pi: np.ndarray,
    gamma: float,
    num_episodes: int,
    rng: np.random.Generator,
    terminal_mask: np.ndarray,
) -> np.ndarray:
    """First-visit MC estimate of v_pi. Shape (n_s,)."""
    raise NotImplementedError


def _smoke_test() -> None:
    print("Implement FV-MC prediction and compare to DP policy_evaluation.")
    print("Tip: use the 2-state toy MDP from Module 02 lab as a unit test.")


if __name__ == "__main__":
    _smoke_test()
