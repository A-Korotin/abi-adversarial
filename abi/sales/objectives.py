"""Sales losses expressed in units of initial indexed portfolio value."""

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from .config import Market


@dataclass(frozen=True)
class SalesObjective:
    """Target sold fraction and nonnegative cost per unit shortfall."""

    target: float = 0.9
    penalty: float = 10.0

    def __post_init__(self):
        if (
            not 0 <= self.target <= 1
            or not np.isfinite(self.penalty)
            or self.penalty < 0
        ):
            raise ValueError("Expected target in [0,1] and finite nonnegative penalty")

    def stochastic(self, metrics: dict, scale: float) -> float:
        """Penalize average per-run shortfall, not shortfall of average sales."""
        return -metrics["revenue"] / scale + self.penalty * metrics["mean_shortfall"]

    def smooth(self, metrics: dict, scale: float, softplus: Callable):
        """Smooth expected-flow shortfall over one percentage point."""
        width = 0.01
        return (
            -metrics["revenue"] / scale
            + self.penalty
            * softplus((self.target - metrics["sold_share"]) / width)
            * width
        )


def portfolio_value(market: Market) -> float:
    """Total currency at week zero market index."""
    return float(market.index[0] * market.area.sum())


DEFAULT_OBJECTIVE = SalesObjective()
