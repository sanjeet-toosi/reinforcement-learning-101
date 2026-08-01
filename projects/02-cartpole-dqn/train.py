"""
Train DQN on Gymnasium CartPole-v1.

Success: average reward ≥ 475 over 100 evaluation episodes (see evaluate.py).

Usage (after implementing stubs):
  python train.py
"""

from __future__ import annotations

from pathlib import Path

# import gymnasium as gym
# from dqn import DQNAgent


CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"
PLOTS_DIR = Path(__file__).resolve().parent / "plots"


def train(
    n_episodes: int = 500,
    max_steps: int = 500,
    seed: int = 0,
) -> None:
    raise NotImplementedError(
        "Create CartPole-v1 env, DQNAgent; loop episodes;\n"
        "log returns; save checkpoint + training curve under plots/"
    )


def main() -> None:
    train()


if __name__ == "__main__":
    main()
