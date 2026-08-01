"""Homework: Tabular Q-learning (off-policy TD control).

Train an ε-greedy Q-learning agent on Gymnasium CliffWalking-v0.
Compare with homework/sarsa.py in the mini-project.
"""

from __future__ import annotations

import numpy as np


def epsilon_greedy(Q: np.ndarray, state: int, epsilon: float, rng: np.random.Generator) -> int:
    """Choose an action with ε-greedy exploration from Q[state]."""
    # TODO
    raise NotImplementedError


def q_learning(
    env,
    num_episodes: int = 500,
    alpha: float = 0.5,
    gamma: float = 1.0,
    epsilon: float = 0.1,
    seed: int = 0,
) -> tuple[np.ndarray, list[float]]:
    """Run tabular Q-learning.

    Args:
        env: Discrete Gymnasium environment.
        num_episodes: Training episodes.
        alpha: Learning rate.
        gamma: Discount.
        epsilon: Behavior-policy exploration rate.
        seed: RNG seed.

    Returns:
        Q: Array (n_states, n_actions).
        returns: List of episodic returns during training.
    """
    # TODO:
    # - init Q
    # - behavior: ε-greedy
    # - target: r + γ max_a Q[s', a]  (0 bootstrap if terminated)
    raise NotImplementedError


if __name__ == "__main__":
    # import gymnasium as gym
    # env = gym.make("CliffWalking-v0")
    # Q, returns = q_learning(env)
    # print(Q.shape, np.mean(returns[-50:]))
    print("Implement q_learning() and train on CliffWalking-v0.")
