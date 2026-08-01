"""
Homework: roll out policies on a simple env and report returns.

You may use Gymnasium CartPole-v1 OR the Gridworld from the lab
(if you implement a step() helper on top of P,R).

Implement:
  1) make_env() -> gymnasium.Env  (CartPole-v1 is fine)
  2) rollout(env, policy_fn, gamma) -> G_0 for one episode
  3) evaluate(policy_fn, n_episodes, gamma, seed) -> (mean, stderr)

policy_fn(obs) -> action (int)

Compare at least:
  - random policy
  - a simple heuristic (CartPole: push toward opposite of pole angle sign)

Stack: NumPy + Gymnasium (+ PyTorch not required).
"""

from __future__ import annotations

from typing import Callable

import numpy as np

Obs = np.ndarray
PolicyFn = Callable[[Obs], int]


def make_env():
    """Create and return a Gymnasium environment."""
    raise NotImplementedError("gym.make('CartPole-v1') or your Gridworld wrapper.")


def rollout(env, policy_fn: PolicyFn, gamma: float) -> float:
    """Run one episode; return discounted return G_0."""
    raise NotImplementedError


def evaluate(
    policy_fn: PolicyFn,
    n_episodes: int,
    gamma: float,
    seed: int = 0,
) -> tuple[float, float]:
    """
    Return (mean_return, stderr) over n_episodes.
    stderr = sample_std / sqrt(n) with ddof=1 (if n>1 else 0).
    """
    raise NotImplementedError


def random_policy(obs: Obs) -> int:
    raise NotImplementedError("Sample a legal action (CartPole: 0 or 1).")


def heuristic_policy(obs: Obs) -> int:
    """
    CartPole obs = [x, x_dot, theta, theta_dot].
    Simple rule: action = 1 if theta > 0 else 0  (or improve it).
    """
    raise NotImplementedError


def _smoke_test() -> None:
    print("Implement make_env, rollout, evaluate, and both policies.")
    print("Then print mean±stderr for random vs heuristic.")


if __name__ == "__main__":
    _smoke_test()
