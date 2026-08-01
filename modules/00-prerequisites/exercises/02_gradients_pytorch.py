"""
Exercise: autograd warm-up.

Task:
    Given θ (requires_grad), compute L = (θ² - 1)² and return dL/dθ via autograd.

Requirements:
- Use only PyTorch autograd (no hand-coded closed form in the graded path)
- Return a Python float
- Do not leak leftover .grad into the caller (zero or use a fresh tensor)

Stack: PyTorch only for this file.
"""

from __future__ import annotations

import torch


def dL_dtheta(theta_value: float) -> float:
    """
    L(θ) = (θ^2 - 1)^2.
    Return ∂L/∂θ at θ = theta_value using autograd.
    """
    raise NotImplementedError("Build the graph, backward, return float grad.")


def _smoke_test() -> None:
    # At θ=2: z=4, L=(4-1)^2=9, dL/dθ = 2(z-1)*2θ = 2*3*4 = 24
    # After implementing:
    # assert abs(dL_dtheta(2.0) - 24.0) < 1e-5
    print("Implement dL_dtheta, then uncomment the assert.")


if __name__ == "__main__":
    _smoke_test()
