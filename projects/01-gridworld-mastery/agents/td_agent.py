"""
Temporal-difference agents for Gridworld.

See: modules/04-td-learning
"""

from __future__ import annotations

from typing import Optional, Tuple

import numpy as np

from gridworld import GridWorld


def sarsa(
    env: GridWorld,
    n_episodes: int = 10_000,
    alpha: float = 0.1,
    epsilon: float = 0.1,
    gamma: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """On-policy SARSA control. Return (Q, pi_greedy)."""
    raise NotImplementedError("Implement SARSA")


def q_learning(
    env: GridWorld,
    n_episodes: int = 10_000,
    alpha: float = 0.1,
    epsilon: float = 0.1,
    gamma: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Off-policy Q-learning control. Return (Q, pi_greedy)."""
    raise NotImplementedError("Implement Q-learning")


def td0_prediction(
    env: GridWorld,
    policy: np.ndarray,
    n_episodes: int = 5_000,
    alpha: float = 0.1,
    gamma: Optional[float] = None,
) -> np.ndarray:
    """TD(0) prediction for a fixed policy. Return V[s]."""
    raise NotImplementedError("Implement TD(0) prediction")
