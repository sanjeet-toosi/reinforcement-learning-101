"""Lab 01: Tabular TD(0) policy evaluation.

Implement TD(0) to estimate V_π for a fixed policy on a small discrete env
(e.g. Gymnasium FrozenLake-v1 with is_slippery=False, or a custom gridworld).

Stack: NumPy + Gymnasium. No neural nets.
"""

from __future__ import annotations

import numpy as np


def td0_prediction(
    env,
    policy: np.ndarray,
    alpha: float = 0.1,
    gamma: float = 0.99,
    num_episodes: int = 5000,
) -> np.ndarray:
    """Estimate state-value function V for a fixed policy with TD(0).

    Args:
        env: Gymnasium env with discrete states (obs is int) and Discrete actions.
        policy: Array of shape (n_states,) with action index per state,
            or (n_states, n_actions) stochastic policy probabilities.
        alpha: Step-size.
        gamma: Discount factor.
        num_episodes: Number of episodes to train.

    Returns:
        V: np.ndarray of shape (n_states,) estimated values.

    Notes:
        - Bootstrap with V[s'] only when not terminated (truncation still bootstraps).
        - V[terminal] stays 0 by never updating from a terminal state as S_t.
    """
    # TODO: initialize V; roll out policy; apply TD(0) update each transition
    raise NotImplementedError


def epsilon_greedy_from_V_or_fixed(
    policy: np.ndarray,
    state: int,
    n_actions: int,
) -> int:
    """Sample an action from a deterministic or stochastic tabular policy."""
    # TODO: if policy.ndim == 1, return policy[state]; else sample from policy[state]
    raise NotImplementedError


if __name__ == "__main__":
    # Smoke test once implemented:
    # import gymnasium as gym
    # env = gym.make("FrozenLake-v1", is_slippery=False)
    # n_states = env.observation_space.n
    # policy = np.zeros(n_states, dtype=int)  # replace with a sensible fixed policy
    # V = td0_prediction(env, policy)
    # print(V.reshape(4, 4))
    print("Implement td0_prediction, then run on FrozenLake or a tiny gridworld.")
