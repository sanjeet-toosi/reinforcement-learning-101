"""Lab 01 — Compare exploration strategies on a tiny bandit or FrozenLake.

Implement at least two of:
  - epsilon_greedy
  - boltzmann (softmax over Q / scores)
  - gaussian / stochastic policy noise (if using continuous toy)

Produce a simple regret or return comparison printout.
"""

from __future__ import annotations

from typing import Protocol

import numpy as np


class Bandit(Protocol):
    n_arms: int

    def pull(self, arm: int) -> float: ...


def epsilon_greedy(
    q_values: np.ndarray,
    epsilon: float,
    rng: np.random.Generator,
) -> int:
    raise NotImplementedError


def boltzmann(
    q_values: np.ndarray,
    temperature: float,
    rng: np.random.Generator,
) -> int:
    """Sample arm ~ softmax(q / temperature)."""
    raise NotImplementedError


def run_bandit_experiment(
    means: np.ndarray,
    steps: int = 1000,
    epsilon: float = 0.1,
    temperature: float = 0.5,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    """Return dict of cumulative reward curves for each strategy."""
    raise NotImplementedError


if __name__ == "__main__":
    means = np.array([0.1, 0.3, 0.8, 0.2])
    curves = run_bandit_experiment(means, steps=50)
    print({k: float(v[-1]) for k, v in curves.items()})
