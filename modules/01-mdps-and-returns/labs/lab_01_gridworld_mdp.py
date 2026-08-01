"""
Lab 01 — Tiny Gridworld MDP (tabular P, R).

Build a deterministic Gridworld:
  - grid of shape (H, W), states flattened row-major: s = r*W + c
  - actions: 0=up, 1=right, 2=down, 3=left
  - walls: bumping into edge (or a wall cell) leaves you in place
  - one goal state (absorbing): all actions stay at goal with reward 0
  - step cost: living_reward (default -1) on non-terminal transitions
  - entering goal: goal_reward (default +10) once, then absorbing zeros

Implement the GridworldMDP methods marked with NotImplementedError.

Stack: NumPy only.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

UP, RIGHT, DOWN, LEFT = 0, 1, 2, 3
ACTION_DELTAS = {
    UP: (-1, 0),
    RIGHT: (0, 1),
    DOWN: (1, 0),
    LEFT: (0, -1),
}


@dataclass
class GridworldMDP:
    height: int
    width: int
    goal: tuple[int, int]
    living_reward: float = -1.0
    goal_reward: float = 10.0
    gamma: float = 0.99

    def __post_init__(self) -> None:
        self.n_s = self.height * self.width
        self.n_a = 4
        self.goal_s = self.rc_to_s(*self.goal)
        # Filled by build()
        self.P: np.ndarray | None = None  # (n_s, n_a, n_s)
        self.R: np.ndarray | None = None  # (n_s, n_a) expected reward

    def rc_to_s(self, r: int, c: int) -> int:
        return r * self.width + c

    def s_to_rc(self, s: int) -> tuple[int, int]:
        return divmod(s, self.width)

    def in_bounds(self, r: int, c: int) -> bool:
        return 0 <= r < self.height and 0 <= c < self.width

    def build(self) -> None:
        """
        Construct self.P and self.R.

        Requirements:
        - P[s,a,:] is a valid distribution
        - goal is absorbing with R[goal,a] == 0 for all a
        - moving into goal from a non-goal state yields goal_reward
        - otherwise living_reward on each transition (including bumps)
        """
        raise NotImplementedError("Fill P and R for the Gridworld.")

    def validate(self) -> None:
        """Raise AssertionError if P/R are inconsistent."""
        assert self.P is not None and self.R is not None
        assert self.P.shape == (self.n_s, self.n_a, self.n_s)
        assert self.R.shape == (self.n_s, self.n_a)
        sums = self.P.sum(axis=-1)
        assert np.allclose(sums, 1.0), "Each P[s,a] must sum to 1"
        assert np.all(self.P >= -1e-12)
        for a in range(self.n_a):
            assert self.P[self.goal_s, a, self.goal_s] == 1.0
            assert self.R[self.goal_s, a] == 0.0


def _smoke_test() -> None:
    mdp = GridworldMDP(height=3, width=4, goal=(2, 3))
    print("Implement GridworldMDP.build(), then call build()+validate().")
    # mdp.build()
    # mdp.validate()
    # print("P shape", mdp.P.shape, "R shape", mdp.R.shape)


if __name__ == "__main__":
    _smoke_test()
