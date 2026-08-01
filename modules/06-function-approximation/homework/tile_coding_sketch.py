"""Homework: Tile-coding feature sketch (1D or 2D).

Implement a minimal tile coder that returns a multi-hot feature vector.
No need to solve a full RL env — unit-test your features on hand-picked points.
"""

from __future__ import annotations

import numpy as np


def tile_code_1d(
    value: float,
    low: float,
    high: float,
    n_tilings: int,
    n_tiles: int,
) -> np.ndarray:
    """Tile-code a scalar into a multi-hot vector of length n_tilings * n_tiles.

    Args:
        value: Scalar continuous coordinate.
        low, high: Inclusive/exclusive range for normalization.
        n_tilings: Number of overlapping tilings.
        n_tiles: Number of tiles per tiling.

    Returns:
        features: np.ndarray dtype float or bool, shape (n_tilings * n_tiles,),
        with approximately `n_tilings` active entries (ones).

    Notes:
        - Offset tiling k by a fraction of a tile width (e.g. k / n_tilings).
        - Clamp or wrap indices into [0, n_tiles).
        - Hashing optional (not required for this sketch).
    """
    # TODO
    raise NotImplementedError


def tile_code_nd(
    state: np.ndarray,
    lows: np.ndarray,
    highs: np.ndarray,
    n_tilings: int,
    n_tiles_per_dim: int,
) -> np.ndarray:
    """Optional stretch: multi-dimensional tile coding.

    Returns a multi-hot vector. Exact layout is up to you — document it in a docstring.
    """
    # TODO (optional)
    raise NotImplementedError


def demo_neighbors() -> None:
    """Print features for nearby points; neighbors should share many active tiles."""
    # TODO: once tile_code_1d works, compare x(0.30) vs x(0.31) vs x(0.90)
    raise NotImplementedError


if __name__ == "__main__":
    # x = tile_code_1d(0.3, 0.0, 1.0, n_tilings=4, n_tiles=8)
    # print(x.reshape(4, 8))
    # print("active count", int(x.sum()))
    print("Implement tile_code_1d; show that nearby values share active tiles.")
