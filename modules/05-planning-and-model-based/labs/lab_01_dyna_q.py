"""Lab 01: Tabular Dyna-Q.

Implement Dyna-Q on a small discrete Gymnasium env (e.g. FrozenLake-v1
is_slippery=False, or CliffWalking-v0). Compare n_planning=0 vs n_planning>0.

Stack: NumPy + Gymnasium.
"""

from __future__ import annotations

from typing import Any

import numpy as np


def epsilon_greedy(Q: np.ndarray, state: int, epsilon: float, rng: np.random.Generator) -> int:
    """ε-greedy action selection."""
    # TODO
    raise NotImplementedError


def dyna_q(
    env,
    num_episodes: int = 200,
    alpha: float = 0.1,
    gamma: float = 0.95,
    epsilon: float = 0.1,
    n_planning: int = 5,
    seed: int = 0,
) -> tuple[np.ndarray, list[float], dict[tuple[int, int], Any]]:
    """Tabular Dyna-Q.

    Args:
        env: Discrete Gymnasium env.
        num_episodes: Number of real-environment episodes.
        alpha: Step-size for Q updates.
        gamma: Discount.
        epsilon: Behavior exploration.
        n_planning: Number of simulated backups after each real transition.
            Use 0 to recover plain Q-learning.
        seed: RNG seed.

    Returns:
        Q: (n_states, n_actions) action-values.
        returns: Episodic returns (real env only).
        model: Mapping (s, a) -> (r, s_next, terminated) or similar.
    """
    # TODO:
    # 1) real ε-greedy step + Q-learning update
    # 2) Model[(s,a)] = (r, s', terminated)
    # 3) for _ in range(n_planning): sample past (s,a); simulate Q-learning update
    raise NotImplementedError


if __name__ == "__main__":
    # import gymnasium as gym
    # env = gym.make("FrozenLake-v1", is_slippery=False)
    # Q0, ret0, _ = dyna_q(env, n_planning=0)
    # Q5, ret5, _ = dyna_q(env, n_planning=5)
    # print(np.mean(ret0[-20:]), np.mean(ret5[-20:]))
    print("Implement dyna_q(); compare n_planning=0 vs >0 on env-step efficiency.")
