"""
Dynamic programming agents for Gridworld.

See: modules/02-bellman-and-dp
"""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np

from gridworld import GridWorld


def policy_evaluation(
    env: GridWorld,
    policy: np.ndarray,
    theta: float = 1e-8,
    max_iters: int = 10_000,
) -> np.ndarray:
    """Iterative policy evaluation. Return V[s] for the given policy.

    policy: array shape (n_states, n_actions) with action probabilities,
            or shape (n_states,) with greedy action indices — document your choice.
    """
    raise NotImplementedError("Implement iterative policy evaluation")


def value_iteration(
    env: GridWorld,
    theta: float = 1e-8,
    max_iters: int = 10_000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Value iteration. Return (V_star, pi_star)."""
    raise NotImplementedError("Implement value iteration")


def policy_iteration(
    env: GridWorld,
    theta: float = 1e-8,
    max_iters: int = 1_000,
) -> Tuple[np.ndarray, np.ndarray]:
    """Policy iteration. Return (V_pi, pi_star)."""
    raise NotImplementedError("Implement policy iteration")


def bellman_residual(env: GridWorld, V: np.ndarray, policy: Optional[np.ndarray] = None) -> float:
    """Max absolute Bellman residual (useful acceptance check)."""
    raise NotImplementedError("Compute max |T V - V| or policy-evaluation residual")
