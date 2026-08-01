"""
Train PPO on Gymnasium Pendulum-v1 (default).

Optional stretch: HalfCheetah — only after Pendulum works; compute-aware, not required.

Usage (after implementing stubs):
  python train.py
"""

from __future__ import annotations

from pathlib import Path

# import gymnasium as gym
# from ppo import PPO, compute_gae


CHECKPOINT_DIR = Path(__file__).resolve().parent / "checkpoints"
PLOTS_DIR = Path(__file__).resolve().parent / "plots"


def train(
    env_id: str = "Pendulum-v1",
    total_steps: int = 200_000,
    seed: int = 0,
) -> None:
    raise NotImplementedError(
        "Collect rollouts → GAE → PPO.update → log returns → save ckpt/curves"
    )


def main() -> None:
    train()


if __name__ == "__main__":
    main()
