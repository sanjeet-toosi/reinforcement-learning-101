"""
Monte Carlo agents for Gridworld.

See: modules/03-monte-carlo
"""

from __future__ import annotations

from typing import Callable, Optional, Tuple

import numpy as np

from gridworld import GridWorld


def first_visit_mc_prediction(
    env: GridWorld,
    policy: Callable[[int], int] | np.ndarray,
    n_episodes: int = 5_000,
    gamma: Optional[float] = None,
) -> np.ndarray:
    """First-visit MC prediction. Return V[s]."""
    raise NotImplementedError("Implement first-visit Monte Carlo prediction")


def mc_control_epsilon_soft(
    env: GridWorld,
    n_episodes: int = 10_000,
    epsilon: float = 0.1,
    gamma: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """On-policy first-visit MC control with ε-soft policies. Return (Q, pi)."""
    raise NotImplementedError("Implement MC control (ε-soft)")


def mc_control_exploring_starts(
    env: GridWorld,
    n_episodes: int = 10_000,
    gamma: Optional[float] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    """Monte Carlo control with exploring starts. Return (Q, pi)."""
    raise NotImplementedError("Implement MC control with exploring starts")
