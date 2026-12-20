"""Reference-dependent utility; NumPy and JAX share these definitions."""

from typing import Any

import numpy as np
from numpy.typing import ArrayLike

DIRECTIONS = (-1.0, 1.0, 1.0)


def value(
    d: ArrayLike, alpha: float, loss_aversion: ArrayLike, xp=np, smooth: float = 0.0
) -> Any:
    """Evaluate signed relative gains with optional mean-field smoothing."""
    if smooth > 0 and alpha != 1.0:
        # differentiable surrogate near zero; exact away in the small-epsilon limit
        g = (d * d + smooth * smooth) ** (alpha / 2) - smooth**alpha
        s = 0.5 * (1 + xp.tanh(d / smooth))
        return g * (s - loss_aversion * (1 - s))
    magnitude = xp.abs(d) ** alpha
    return xp.where(d >= 0, magnitude, -loss_aversion * magnitude)


def utility(
    features: ArrayLike,
    refs: ArrayLike,
    weights: ArrayLike,
    loss_aversion: ArrayLike,
    alpha: float,
    xp=np,
    smooth: float = 0.0,
) -> Any:
    """Reduce broadcast feature arrays (...,3) over price, area and quality."""
    d = xp.log(features / refs) * xp.asarray(DIRECTIONS)
    return xp.sum(weights * value(d, alpha, loss_aversion, xp, smooth), axis=-1)
