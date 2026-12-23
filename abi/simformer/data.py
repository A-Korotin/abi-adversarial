"""Joint training examples for one fixed portfolio and exogenous scenario."""

import numpy as np

from abi.sales import Market, PolicyParameters, simulate
from abi.sales.calibration import NAMES as PHI_NAMES, decode, encode

THETA_NAMES = PolicyParameters._fields
X_NAMES = (
    "sold_quarter", "sold_half", "sold_share", "revenue", "mean_price_m2",
    "area_sellthrough_gap", "location_sellthrough_gap",
    "ticket_sellthrough_gap", "median_ticket",
)
NAMES = PHI_NAMES + THETA_NAMES + X_NAMES
D = len(NAMES)
PHI, THETA, X = np.split(np.arange(D), [len(PHI_NAMES), D - len(X_NAMES)])

# Uniform in calibration coordinates, centered on the supplied market.
RADIUS = np.array([0.8, 0.45, 0.5, 0.7, 1.5, 0.7, 1, 1, 0.7, 0.55, 0.6, 0.6, 1.5])
THETA_LO = np.array([-1.2, -1, -2, -6, -6])
THETA_HI = np.array([1.2, 1, 2, 0, 0])


def _sellthrough_gap(values: np.ndarray, sold: np.ndarray) -> float:
    """High-minus-low sell-through around the initial portfolio median.

    Exclude median ties. A homogeneous portfolio carries no contrast (zero).
    Group boundaries use the full starting portfolio, never only sold units.
    """
    median = np.median(values)
    low = values < median
    high = values > median
    if not low.any() or not high.any():
        return 0.0
    return float(sold[high].mean() - sold[low].mean())


def observations(result: dict) -> np.ndarray:
    """Extract time, revenue and sale-composition observations.

    The original model's mean exposure is a function of its sales curve.
    Segment contrasts provide additional information about *which* units sold.
    All inputs are observable from initial listings and transaction records;
    no simulated latent buyer state is used. Values are finite even with no
    transactions or a homogeneous portfolio.
    """
    history = np.asarray(result["sold_history"], dtype=float)
    sold_at = np.asarray(result["sold_at"])
    price = np.asarray(result["sale_price"], dtype=float)
    area = np.asarray(result["property_area"], dtype=float)
    location = np.asarray(result["property_location"], dtype=float)
    start_price = np.asarray(result["start_price_m2"], dtype=float)
    if history.ndim != 1 or not history.size:
        raise ValueError("Expected finite nonempty sales history")
    if area.ndim != 1 or not area.size or any(
        x.shape != area.shape for x in (sold_at, price, location, start_price)
    ):
        raise ValueError("Expected one observation per initial listing")
    if not all(np.isfinite(x).all() for x in (history, sold_at, price, area, location, start_price)):
        raise ValueError("Non-finite listing or sales observations")
    if np.any(area <= 0) or np.any(location <= 0) or np.any(start_price <= 0):
        raise ValueError("Listing characteristics and initial prices must be positive")
    sold = sold_at >= 0
    # Integer index of the end of ceil(T/4), ceil(T/2) weeks.
    quarter, half = history[[(len(history) - 1) // 4, (len(history) - 1) // 2]]
    return np.array([
        quarter, half, result["sold_share"], result["revenue"],
        result["mean_price_m2"],
        _sellthrough_gap(area, sold),
        _sellthrough_gap(location, sold),
        _sellthrough_gap(start_price * area, sold),
        float(np.median(price[sold] * area[sold])) if sold.any() else 0.0,
    ])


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
