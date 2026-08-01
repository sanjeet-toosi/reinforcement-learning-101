"""
Compare DP, MC, and TD on the same Gridworld and save value plots.

Usage (after implementing stubs):
  python run_compare.py
"""

from __future__ import annotations

from pathlib import Path

# from agents import dp_agent, mc_agent, td_agent
# from gridworld import build_default_env


PLOTS_DIR = Path(__file__).resolve().parent / "plots"


def plot_values(V, title: str, path: Path, shape: tuple[int, int]) -> None:
    """Save a heatmap of V reshaped to the grid."""
    raise NotImplementedError("Plot and save value heatmap")


def main() -> None:
    raise NotImplementedError(
        "1) Build env\n"
        "2) Run DP → V_star, pi_star\n"
        "3) Run MC / TD\n"
        "4) Save plots under plots/\n"
        "5) Print a short comparison table (avg return, residual, episodes)"
    )


if __name__ == "__main__":
    main()
