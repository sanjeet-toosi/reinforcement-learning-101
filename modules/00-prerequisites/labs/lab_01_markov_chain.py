"""
Lab 01 — Simulate a tiny Markov chain.

You are given a 2-state row-stochastic transition matrix P.
Implement:
  1) sample_next_state(P, s, rng) -> next state index
  2) simulate(P, s0, horizon, rng) -> array of states shape (horizon+1,)
  3) empirical_occupancy(states) -> frequency of each state (sums to 1)
  4) stationary_closed_form_two_state(P) -> μ for the 2×2 case (solve μP=μ)

Compare empirical occupancy (long horizon) to the closed form.

Stack: NumPy only.
"""

from __future__ import annotations

import numpy as np


def sample_next_state(P: np.ndarray, s: int, rng: np.random.Generator) -> int:
    """Draw S' ~ Categorical(P[s])."""
    raise NotImplementedError


def simulate(
    P: np.ndarray, s0: int, horizon: int, rng: np.random.Generator
) -> np.ndarray:
    """
    Return states[0]=s0, states[t+1] ~ P[states[t]].
    Shape: (horizon + 1,)
    """
    raise NotImplementedError


def empirical_occupancy(states: np.ndarray, n_states: int) -> np.ndarray:
    """Fraction of time spent in each state. Shape (n_states,), sums to 1."""
    raise NotImplementedError


def stationary_closed_form_two_state(P: np.ndarray) -> np.ndarray:
    """
    For 2x2 row-stochastic P, return stationary μ as shape (2,).

    Hint: μ0 = P10 / (P01 + P10) for the standard two-state formula
    when the chain is irreducible (or solve (P-I)^T μ^T = 0 with μ0+μ1=1).
    """
    raise NotImplementedError


def _smoke_test() -> None:
    P = np.array([[0.9, 0.1], [0.5, 0.5]], dtype=float)
    rng = np.random.default_rng(0)
    print("Implement the four functions, then compare occupancy to closed form.")
    print("Example P:\n", P)
    # After implementing:
    # mu = stationary_closed_form_two_state(P)
    # states = simulate(P, s0=0, horizon=100_000, rng=rng)
    # hat = empirical_occupancy(states, n_states=2)
    # print("mu*", mu, "empirical", hat)


if __name__ == "__main__":
    _smoke_test()
