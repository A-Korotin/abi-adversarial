"""Joint training examples for one fixed portfolio and exogenous scenario."""

import numpy as np

from abi.sales import Market, PolicyParameters, simulate
from abi.sales.calibration import NAMES as PHI_NAMES, decode, encode

THETA_NAMES = PolicyParameters._fields
X_NAMES = (
    "sold_quarter", "sold_half", "sold_share", "revenue", "mean_price_m2",
    "mean_exposure",
)
NAMES = PHI_NAMES + THETA_NAMES + X_NAMES
D = len(NAMES)
PHI, THETA, X = np.split(np.arange(D), [len(PHI_NAMES), D - len(X_NAMES)])

# Uniform in calibration coordinates, centered on the supplied market.
RADIUS = np.array([0.8, 0.45, 0.5, 0.7, 1.5, 0.7, 1, 1, 0.7, 0.55, 0.6, 0.6, 1.5])
THETA_LO = np.array([-1.2, -1, -2, -6, -6])
THETA_HI = np.array([1.2, 1, 2, 0, 0])


def observations(result: dict) -> np.ndarray:
    """Extract finite sales KPIs, including portfolios with zero transactions."""
    history = np.asarray(result["sold_history"])
    quarter, half = history[[(len(history) - 1) // 4, (len(history) - 1) // 2]]
    return np.array([quarter, half, *(result[name] for name in X_NAMES[2:])])


def generate(market: Market, n: int, seed: int = 0) -> np.ndarray:
    """Return n independent rows [encoded market, policy, observations]."""
    if n < 1:
        raise ValueError("n must be positive")
    rng = np.random.default_rng(seed)
    phi = encode(market) + rng.uniform(-RADIUS, RADIUS, (n, len(PHI)))
    theta = rng.uniform(THETA_LO, THETA_HI, (n, len(THETA)))
    seeds = rng.integers(0, 2**31, n)
    x = [
        observations(simulate(decode(market, p), t, int(s)))
        for p, t, s in zip(phi, theta, seeds)
    ]
    return np.column_stack((phi, theta, x))
