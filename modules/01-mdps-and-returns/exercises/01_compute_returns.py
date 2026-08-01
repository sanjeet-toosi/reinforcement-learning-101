"""
Exercise: discounted returns G_t.

Implement:
  discount_cumsum(rewards, gamma) -> np.ndarray of G_t

Contract:
- rewards: shape (T,) = [R_1, R_2, ..., R_T]
- returns: shape (T,) = [G_0, G_1, ..., G_{T-1}]
- Use the backward recursion G_t = R_{t+1} + gamma * G_{t+1}, G_T=0
- O(T) time, not O(T^2)

Stack: NumPy only.
"""

from __future__ import annotations

import numpy as np


def discount_cumsum(rewards: np.ndarray, gamma: float) -> np.ndarray:
    """Return discounted returns aligned with rewards as specified above."""
    raise NotImplementedError("Implement backward discounting.")


def _smoke_test() -> None:
    rewards = np.array([1.0, 2.0, 3.0])
    gamma = 0.5
    # Expected: G2=3, G1=2+0.5*3=3.5, G0=1+0.5*3.5=2.75
    # out = discount_cumsum(rewards, gamma)
    # assert np.allclose(out, [2.75, 3.5, 3.0])
    print("Implement discount_cumsum, then uncomment asserts.")


if __name__ == "__main__":
    _smoke_test()
