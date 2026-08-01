"""
Exercise: expectations from a pmf and from samples.

Tasks:
1) expected_value(values, probs) -> exact E[X] under a discrete pmf
2) sample_mean(samples) -> Monte Carlo estimate of E[X]

Requirements:
- values, probs are 1-D NumPy arrays; probs >= 0 and sum to 1 (within 1e-6)
- Raise ValueError on shape mismatch or invalid probs
- sample_mean uses np.mean

Stack: NumPy only for this file.
"""

from __future__ import annotations

import numpy as np


def expected_value(values: np.ndarray, probs: np.ndarray) -> float:
    """Return sum_i values[i] * probs[i]."""
    raise NotImplementedError("Implement exact expectation under the pmf.")


def sample_mean(samples: np.ndarray) -> float:
    """Return the arithmetic mean of samples."""
    raise NotImplementedError("Implement sample mean.")


def _smoke_test() -> None:
    values = np.array([0.0, 10.0])
    probs = np.array([0.7, 0.3])
    # Exact: 0*0.7 + 10*0.3 = 3.0
    # After implementing:
    # assert abs(expected_value(values, probs) - 3.0) < 1e-8
    # rng = np.random.default_rng(0)
    # samples = rng.choice(values, size=50_000, p=probs)
    # assert abs(sample_mean(samples) - 3.0) < 0.1
    print("Implement expected_value and sample_mean, then uncomment asserts.")


if __name__ == "__main__":
    _smoke_test()
