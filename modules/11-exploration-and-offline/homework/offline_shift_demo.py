"""Homework — Toy offline distributional-shift demo.

Build a tiny MDP / dataset where:
  1) Behavior policy only covers a subset of actions
  2) Naive fitted Q-iteration / tabular Q on D invents high values for OOD actions
  3) Greedy π w.r.t. that Q fails at eval
  4) (Optional) A conservative penalty or support constraint avoids the failure

No MuJoCo. NumPy is enough; PyTorch optional.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class ToyMdp:
    """Simple discrete MDP — fill in transitions/rewards."""

    n_states: int = 3
    n_actions: int = 3


def make_behavior_dataset(
    mdp: ToyMdp,
    n_transitions: int = 500,
    seed: int = 0,
) -> list[tuple[int, int, float, int, bool]]:
    """Sample (s, a, r, s', done) only from a restricted behavior support."""
    raise NotImplementedError


def fitted_q_iteration(
    dataset: list[tuple[int, int, float, int, bool]],
    n_states: int,
    n_actions: int,
    gamma: float = 0.9,
    n_iters: int = 50,
) -> np.ndarray:
    """Return Q table — naive Bellman updates on the batch (watch OOD)."""
    raise NotImplementedError


def evaluate_greedy(mdp: ToyMdp, Q: np.ndarray, episodes: int = 20, seed: int = 1) -> float:
    raise NotImplementedError


def conservative_penalty_demo(
    dataset: list[tuple[int, int, float, int, bool]],
    n_states: int,
    n_actions: int,
) -> np.ndarray:
    """Optional: Q with a simple penalty / mask on unsupported (s,a)."""
    raise NotImplementedError


if __name__ == "__main__":
    mdp = ToyMdp()
    # data = make_behavior_dataset(mdp)
    # Q = fitted_q_iteration(data, mdp.n_states, mdp.n_actions)
    # print("naive eval", evaluate_greedy(mdp, Q))
    raise SystemExit("Implement stubs, then remove this exit.")
