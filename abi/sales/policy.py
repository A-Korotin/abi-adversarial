"""Five-parameter hedonic dynamic pricing policy (price / market index)."""

from dataclasses import dataclass
from typing import Any, NamedTuple, Protocol, TYPE_CHECKING

import numpy as np
from numpy.typing import ArrayLike, NDArray


class PolicyParameters(NamedTuple):
    """Unconstrained coefficients in optimizer order. Last two use softplus."""

    intercept: float = 0.0
    log_area: float = 0.0
    location: float = 0.0
    discount: float = -5.0
    inventory: float = -5.0

    def to_vector(self) -> NDArray[np.float64]:
        """Return a fresh optimizer vector."""
        return np.asarray(self, dtype=float)

    @classmethod
    def from_vector(cls, vector: ArrayLike) -> "PolicyParameters":
        """Validate concrete inputs outside traced calculations."""
        values = np.asarray(vector, dtype=float)
        if values.shape != (DIM,) or not np.isfinite(values).all():
            raise ValueError(f"theta must contain {DIM} finite parameters")
        return cls(*values)


DIM = len(PolicyParameters._fields)
LOGIT_LIMIT = 60.0


@dataclass(frozen=True)
class PricingConfig:
    """Positive area (m2), quality, weeks and ordered multiples of market index."""

    reference_area: float = 55.0
    reference_location: float = 0.65
    time_scale: float = 52.0
    min_price_ratio: float = 0.5
    max_price_ratio: float = 1.5

    def __post_init__(self):
        values = np.asarray(
            [
                self.reference_area,
                self.reference_location,
                self.time_scale,
                self.min_price_ratio,
                self.max_price_ratio,
            ]
        )
        if (
            not np.isfinite(values).all()
            or np.any(values <= 0)
            or self.min_price_ratio > self.max_price_ratio
        ):
            raise ValueError(
                "Expected positive finite pricing scales and ordered limits"
            )


def prices(
    theta: ArrayLike,
    area: ArrayLike,
    location: ArrayLike,
    unsold_share: ArrayLike,
    age: ArrayLike,
    index: ArrayLike,
    config: PricingConfig = PricingConfig(),
    xp=np,
) -> Any:
    """Unit prices (N,) for a common inventory fraction and age in weeks."""
    # The original API allowed the array namespace as seventh argument.
    if hasattr(config, "logaddexp"):
        xp, config = config, PricingConfig()
    intercept, log_area, quality, discount, inventory = theta
    z = (
        intercept
        + log_area * xp.log(area / config.reference_area)
        + quality * (location - config.reference_location)
        - xp.logaddexp(0.0, discount) * age / config.time_scale
        + xp.logaddexp(0.0, inventory) * (1 - unsold_share)
    )
    sigmoid = 1 / (1 + xp.exp(-xp.clip(z, -LOGIT_LIMIT, LOGIT_LIMIT)))
    return index * (
        config.min_price_ratio
        + (config.max_price_ratio - config.min_price_ratio) * sigmoid
    )


def initial_theta() -> NDArray[np.float64]:
    """Neutral initial level with weak discount and inventory effects."""
    return PolicyParameters().to_vector()


# The stochastic simulator accepts a concrete policy; the existing differentiable
# mean-field path continues to use the array-namespace function above.
if TYPE_CHECKING:
    from .config import Market


class PricePolicy(Protocol):
    def unit_prices(
        self, market: "Market", week: int, unsold_share: float, age: ArrayLike
    ) -> NDArray[np.float64]:
        """Return one price per square metre for each portfolio unit."""
        ...


@dataclass(frozen=True)
class ParametricPolicy:
    parameters: PolicyParameters = PolicyParameters()

    def unit_prices(self, market, week, unsold_share, age):
        return prices(
            self.parameters, market.area, market.location, unsold_share,
            age, market.index[week], market.pricing,
        )
