"""
Custom Gymnasium environment stub for Project 04.

Replace MiniEnv with your environment. Keep the Gymnasium API.
See: modules/01-mdps-and-returns, modules/12-capstone
"""

from __future__ import annotations

from typing import Any, Optional, Tuple

import numpy as np

try:
    import gymnasium as gym
    from gymnasium import spaces
except ImportError as e:  # pragma: no cover
    raise ImportError("Install gymnasium (see requirements.txt)") from e


class MiniEnv(gym.Env):
    """Toy template — redesign state, actions, and rewards for your problem.

    Metadata and render_mode are optional for the core path.
    """

    metadata = {"render_modes": ["human", "ansi"], "render_fps": 4}

    def __init__(self, render_mode: Optional[str] = None) -> None:
        super().__init__()
        self.render_mode = render_mode
        # TODO: set real spaces for your MDP
        self.observation_space = spaces.Box(low=0.0, high=1.0, shape=(2,), dtype=np.float32)
        self.action_space = spaces.Discrete(2)
        raise NotImplementedError("Configure observation_space, action_space, and internal state")

    def reset(
        self, *, seed: Optional[int] = None, options: Optional[dict] = None
    ) -> Tuple[np.ndarray, dict]:
        super().reset(seed=seed)
        raise NotImplementedError("Return (observation, info)")

    def step(self, action: Any) -> Tuple[np.ndarray, float, bool, bool, dict]:
        """Return (obs, reward, terminated, truncated, info)."""
        raise NotImplementedError("Transition dynamics + reward + termination")

    def render(self):
        raise NotImplementedError("Optional: human/ansi rendering")

    def close(self):
        pass


def make_env(**kwargs) -> gym.Env:
    """Factory used by train_agent.py."""
    raise NotImplementedError("Return a configured MiniEnv (or your Env subclass)")
