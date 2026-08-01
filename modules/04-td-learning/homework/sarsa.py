"""Homework: Tabular SARSA (on-policy TD control).

Train an ε-greedy SARSA agent on Gymnasium CliffWalking-v0 (or FrozenLake).
"""

from __future__ import annotations

import numpy as np


def epsilon_greedy(Q: np.ndarray, state: int, epsilon: float, rng: np.random.Generator) -> int:
    """Choose an action with ε-greedy exploration from Q[state]."""
    # TODO
    raise NotImplementedError


def sarsa(
    env,
    num_episodes: int = 500,
    alpha: float = 0.5,
    gamma: float = 1.0,
    epsilon: float = 0.1,
    seed: int = 0,
) -> tuple[np.ndarray, list[float]]:
    """Run tabular SARSA.

    Args:
        env: Discrete Gymnasium environment.
        num_episodes: Training episodes.
        alpha: Learning rate.
        gamma: Discount.
        epsilon: Exploration rate (constant or decay inside if you wish).
        seed: RNG seed.

    Returns:
        Q: Array (n_states, n_actions).
        returns: List of episodic returns (undiscounted sum of rewards is fine for CliffWalking).
    """
    # TODO:
    # - init Q
    # - for each episode: pick A, then loop S,A,R,S',A' updates
    # - handle terminated vs truncated for bootstrap
    raise NotImplementedError


if __name__ == "__main__":
    # import gymnasium as gym
    # env = gym.make("CliffWalking-v0")
    # Q, returns = sarsa(env)
    # print(Q.shape, np.mean(returns[-50:]))
    print("Implement sarsa() and train on CliffWalking-v0.")
