"""
Evaluate a trained DQN checkpoint on CartPole-v1.

Report mean ± std return over ≥ 100 episodes. Pass bar: mean ≥ 475.
"""

from __future__ import annotations

from pathlib import Path

# import gymnasium as gym
# import torch
# from dqn import QNetwork, DQNAgent


def evaluate(
    checkpoint_path: Path,
    n_episodes: int = 100,
    seed: int = 0,
) -> float:
    """Return mean episode reward. Raise or warn if below 475."""
    raise NotImplementedError("Load weights, run greedy policy, print mean/std")


def main() -> None:
    ckpt = Path(__file__).resolve().parent / "checkpoints" / "dqn_cartpole.pt"
    evaluate(ckpt)


if __name__ == "__main__":
    main()
