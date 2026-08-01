"""Lab 01: Linear function approximation for control (semi-gradient Q-learning).

Featurize a small env (CartPole-v1 with hand-crafted features, or a discretized
continuous state) and learn w online.

Stack: NumPy + Gymnasium. (PyTorch optional; NumPy is enough here.)
"""

from __future__ import annotations

import numpy as np


def featurize(state: np.ndarray, action: int, n_actions: int) -> np.ndarray:
    """Map (state, action) → feature vector x(s,a).

    Suggested approach:
      - build state features φ(s) (e.g. raw state, or scaled/polynomial)
      - place φ(s) into the action-a block of a length (n_actions * d_s) vector
    """
    # TODO
    raise NotImplementedError


def q_hat(w: np.ndarray, state: np.ndarray, action: int, n_actions: int) -> float:
    """Return wᵀ x(s,a)."""
    # TODO
    raise NotImplementedError


def epsilon_greedy(
    w: np.ndarray,
    state: np.ndarray,
    n_actions: int,
    epsilon: float,
    rng: np.random.Generator,
) -> int:
    """ε-greedy over Q̂(s, ·, w)."""
    # TODO
    raise NotImplementedError


def linear_fa_q_learning(
    env,
    num_episodes: int = 500,
    alpha: float = 0.01,
    gamma: float = 0.99,
    epsilon: float = 0.1,
    seed: int = 0,
) -> tuple[np.ndarray, list[float]]:
    """Semi-gradient Q-learning with linear FA.

    Returns:
        w: Learned weight vector.
        returns: Episodic returns.
    """
    # TODO:
    # - init w
    # - for each transition: U = r + γ max_a' Q̂(s',a') (or r if terminated)
    # - δ = U - Q̂(s,a); w ← w + α δ x(s,a)
    # - careful: truncated ≠ terminated for bootstrap
    raise NotImplementedError


if __name__ == "__main__":
    # import gymnasium as gym
    # env = gym.make("CartPole-v1")
    # w, returns = linear_fa_q_learning(env)
    # print(w.shape, np.mean(returns[-20:]))
    print("Implement linear FA Q-learning; try CartPole with simple features.")
