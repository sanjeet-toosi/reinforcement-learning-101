"""Lab 01: Experience replay buffer for DQN.

Implement a circular replay buffer with add/sample/len.
Stack: NumPy (PyTorch conversion can happen in the trainer).
"""

from __future__ import annotations

import numpy as np


class ReplayBuffer:
    """Fixed-capacity circular buffer of transitions (s, a, r, s', done)."""

    def __init__(self, capacity: int, obs_shape: tuple[int, ...]) -> None:
        """Allocate storage arrays.

        Args:
            capacity: Max transitions stored.
            obs_shape: Shape of a single observation (e.g. (4,) for CartPole).
        """
        # TODO: allocate s, a, r, s_next, done arrays; set idx/size
        raise NotImplementedError

    def add(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        """Insert one transition, overwriting the oldest when full."""
        # TODO
        raise NotImplementedError

    def sample(self, batch_size: int) -> tuple[np.ndarray, ...]:
        """Uniformly sample a batch.

        Returns:
            obs, actions, rewards, next_obs, dones
            with batch dimension first. dtypes suitable for torch conversion.
        """
        # TODO: sample indices from [0, size); gather rows
        raise NotImplementedError

    def __len__(self) -> int:
        """Number of valid transitions currently stored."""
        # TODO
        raise NotImplementedError


if __name__ == "__main__":
    # buf = ReplayBuffer(capacity=100, obs_shape=(4,))
    # for i in range(10):
    #     o = np.zeros(4, dtype=np.float32)
    #     buf.add(o, a=i % 2, reward=1.0, next_obs=o, done=False)
    # batch = buf.sample(4)
    # print(len(buf), [x.shape for x in batch])
    print("Implement ReplayBuffer; verify add/sample shapes and overwrite.")
