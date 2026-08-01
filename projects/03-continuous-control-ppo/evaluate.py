"""
Evaluate a trained PPO policy (Pendulum-v1 by default).
"""

from __future__ import annotations

from pathlib import Path

# import gymnasium as gym
# import torch
# from ppo import ActorCritic


def evaluate(
    checkpoint_path: Path,
    env_id: str = "Pendulum-v1",
    n_episodes: int = 20,
    seed: int = 0,
) -> float:
    """Return mean episode return under eval policy (e.g. mean action)."""
    raise NotImplementedError("Load ActorCritic weights and roll out eval episodes")


def main() -> None:
    ckpt = Path(__file__).resolve().parent / "checkpoints" / "ppo_pendulum.pt"
    evaluate(ckpt)


if __name__ == "__main__":
    main()
