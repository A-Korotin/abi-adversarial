"""Stochastic primary-market agent simulation."""
import numpy as np
from .population import generate
from .policy import prices, initial_theta
from .kernel import step
from .metrics import summarize


def simulate(market, theta=None, seed=0, linear=False):
    theta = initial_theta() if theta is None else np.asarray(theta, dtype=float)
    if theta.shape != (5,) or not np.all(np.isfinite(theta)):
        raise ValueError("theta must contain 5 finite parameters")
    b = generate(market, seed)
    refs = b.refs.copy()
    active = np.zeros(len(b.arrival), bool)
    sold_at = np.full(market.N, -1, int)
    sale_price = np.zeros(market.N)
    start_price = prices(theta, market.area, market.location, 1., 0., market.index[0])
    hist = []
    flow = []
    for t in range(market.T):
        price = prices(theta, market.area, market.location, np.mean(sold_at<0), t, market.index[t])
        flow.append(step(market,b,t,price,refs,active,sold_at,sale_price,seed,linear))
        hist.append(np.mean(sold_at>=0))
    out = summarize(market, sold_at, sale_price, start_price, hist)
    out.update(arrivals=np.bincount(b.arrival, minlength=market.T),
               flows=np.asarray(flow), active_buyers=int(active.sum()))
    return out
