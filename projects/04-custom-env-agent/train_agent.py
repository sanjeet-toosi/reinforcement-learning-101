"""
Train a curriculum agent on your custom Gymnasium env.

Pick any method from the course that fits your action space
(tabular DP/MC/TD, DQN, REINFORCE, A2C, PPO, ...).

Usage (after implementing stubs):
  python train_agent.py
"""

from __future__ import annotations

from pathlib import Path

# from env_template import make_env


PLOTS_DIR = Path(__file__).resolve().parent / "plots"


def train(seed: int = 0) -> None:
    raise NotImplementedError(
        "make_env() → choose agent → train → save curve under plots/ → print eval metric"
    )


def main() -> None:
    train()


if __name__ == "__main__":
    main()
