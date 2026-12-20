"""Matched linear-utility control, same arrivals and decision noise."""

import numpy as np

from .config import Market
from .simulate import simulate


def linear_baseline(
    market: Market, theta: np.ndarray | None = None, seed: int = 0
) -> dict:
    """Use unit curvature and loss aversion with unchanged buyer draws."""
    return simulate(market, theta, seed, linear=True)
