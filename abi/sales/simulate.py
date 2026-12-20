"""Stochastic primary-market agent simulation."""

import numpy as np

from .config import Market
from .kernel import step
from .metrics import summarize
from .policy import PolicyParameters, initial_theta, prices
from .population import generate


def simulate(
    market: Market, theta: np.ndarray | None = None, seed: int = 0, linear: bool = False
) -> dict:
    """Run weekly sales. Flow columns count purchases, competitor sales and exits."""
    theta = (
        initial_theta()
        if theta is None
        else PolicyParameters.from_vector(theta).to_vector()
    )
    b = generate(market, seed)
    refs = b.refs.copy()
    active = np.zeros(len(b.arrival), bool)
    sold_at = np.full(market.N, -1, int)
    sale_price = np.zeros(market.N)
    start_price = prices(
        theta, market.area, market.location, 1.0, 0.0, market.index[0], market.pricing
    )
    hist = np.empty(market.T)
    flow = np.empty((market.T, 3), dtype=int)
    sold = 0
    for t in range(market.T):
        price = start_price if t == 0 else prices(
            theta,
            market.area,
            market.location,
            (market.N - sold) / market.N,
            t,
            market.index[t],
            market.pricing,
        )
        flow[t] = step(
            market, b, t, price, refs, active, sold_at, sale_price, seed, linear
        )
        sold += flow[t, 0]
        hist[t] = sold / market.N
    out = summarize(market, sold_at, sale_price, start_price, hist)
    out.update(
        arrivals=np.bincount(b.arrival, minlength=market.T),
        flows=flow,
        active_buyers=int(active.sum()),
    )
    return out
