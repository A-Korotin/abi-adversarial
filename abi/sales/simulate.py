"""Stochastic primary-market agent simulation."""

import numpy as np

from .config import Market
from .kernel import step
from .metrics import summarize
from .policy import ParametricPolicy, PolicyParameters, PricePolicy
from .population import generate


def simulate(
    market: Market, theta: np.ndarray | None = None, seed: int = 0,
    linear: bool = False, *, policy: PricePolicy | None = None,
    listing_week: np.ndarray | None = None,
) -> dict:
    """Run weekly sales, optionally with external prices and staged listings.

    Listing weeks are relative to the simulation start (negative means already
    listed); all portfolio units must enter before T. Previously sold units
    must be excluded from the input portfolio. No actual sale outcomes enter
    this function. Buyer pools start empty in each run.
    """
    if policy is not None and theta is not None:
        raise ValueError("Provide either theta or policy, not both")
    if policy is None:
        parameters = PolicyParameters() if theta is None else PolicyParameters.from_vector(theta)
        policy = ParametricPolicy(parameters)
    if listing_week is None:
        listing = np.zeros(market.N, dtype=int)
    else:
        listing = np.asarray(listing_week)
        if (listing.shape != (market.N,) or not np.issubdtype(listing.dtype, np.integer)
                or np.any(listing >= market.T)):
            raise ValueError("listing_week must contain N integer weeks before T")

    b = generate(market, seed)
    refs = b.refs.copy()
    active = np.zeros(len(b.arrival), bool)
    sold_at = np.full(market.N, -1, int)
    sale_price = np.zeros(market.N)
    start_price = np.zeros(market.N)
    hist = np.empty(market.T)
    flow = np.empty((market.T, 3), dtype=int)
    sold = 0
    for t in range(market.T):
        available = listing <= t
        listed = int(available.sum())
        age = np.maximum(0, t - listing)
        price = np.asarray(policy.unit_prices(
            market, t, (listed - sold) / listed if listed else 1.0, age
        ), dtype=float)
        if price.shape != (market.N,) or not np.isfinite(price).all() or np.any(price <= 0):
            raise ValueError("Policy must return N positive finite unit prices")
        entering = available if t == 0 else listing == t
        start_price[entering] = price[entering]
        flow[t] = step(
            market, b, t, price, refs, active, sold_at, sale_price, seed, linear,
            available=available,
        )
        sold += flow[t, 0]
        hist[t] = sold / market.N
    out = summarize(market, sold_at, sale_price, start_price, hist, listing_week=listing)
    out.update(
        arrivals=np.bincount(b.arrival, minlength=market.T),
        flows=flow,
        active_buyers=int(active.sum()),
    )
    return out
