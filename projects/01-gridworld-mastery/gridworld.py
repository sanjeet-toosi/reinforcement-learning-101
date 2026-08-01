"""
Gridworld environment for Project 01.

Implement a small discrete Gridworld used by DP, MC, and TD agents.
Keep the transition model explicit enough that DP can use P and R.

Required modules:
  - modules/02-bellman-and-dp
  - modules/03-monte-carlo
  - modules/04-td-learning
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np

# Actions: 0=UP, 1=RIGHT, 2=DOWN, 3=LEFT (suggested; document your choice)
Action = int
State = int


class GridWorld:
    """Tabular Gridworld MDP.

    Suggested API (adapt if needed, but keep DP/MC/TD compatible):
      - n_states, n_actions, gamma
      - reset() -> state
      - step(action) -> (next_state, reward, terminated, truncated, info)
      - transition model helpers for DP: P[s][a] -> list of (prob, s', r)
    """

    def __init__(
        self,
        height: int = 4,
        width: int = 4,
        gamma: float = 0.9,
        seed: Optional[int] = None,
    ) -> None:
        self.height = height
        self.width = width
        self.gamma = gamma
        self.n_actions = 4
        self.n_states = height * width
        self._rng = np.random.default_rng(seed)
        self.state: Optional[State] = None
        # TODO: define start, terminals, walls, reward structure
        raise NotImplementedError("Define GridWorld layout and transition model")

    def reset(self, *, seed: Optional[int] = None) -> State:
        raise NotImplementedError("Reset agent to start state")

    def step(self, action: Action) -> Tuple[State, float, bool, bool, dict]:
        """Return (next_state, reward, terminated, truncated, info)."""
        raise NotImplementedError("Apply action and return transition")

    def transitions(self, state: State, action: Action) -> List[Tuple[float, State, float]]:
        """Return list of (probability, next_state, reward) for DP."""
        raise NotImplementedError("Expose P(s', r | s, a) for dynamic programming")

    def state_to_coord(self, state: State) -> Tuple[int, int]:
        raise NotImplementedError

    def coord_to_state(self, row: int, col: int) -> State:
        raise NotImplementedError


def build_default_env(**kwargs) -> GridWorld:
    """Factory used by run_compare.py — keep signature stable."""
    raise NotImplementedError("Return a configured GridWorld instance")
