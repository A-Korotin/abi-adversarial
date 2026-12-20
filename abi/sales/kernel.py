"""One market step: hard budget constraints and exclusive irreversible sales."""

import numpy as np

from .config import Market
from .population import Buyers
from .prospect import utility

WEEKLY_STREAM = 172


def _choose(utilities: np.ndarray, uniform: float) -> int:
    """Inverse CDF of stabilized multinomial logit with waiting last."""
    weights = np.exp(utilities - utilities.max())
    index = np.searchsorted(np.cumsum(weights), uniform * weights.sum(), side="right")
    return min(index, len(weights) - 1)


def step(
    market: Market,
    buyers: Buyers,
    t: int,
    price: np.ndarray,
    refs: np.ndarray,
    active: np.ndarray,
    sold_at: np.ndarray,
    sale_price: np.ndarray,
    seed: int,
    linear: bool = False,
) -> tuple[int, int, int]:
    """Mutate buyer and sale arrays in place, returning three weekly flow counts."""
    p = market.population
    alpha = 1.0 if linear else market.prospect.alpha
    # Per-week independent streams with fixed buyer-index keys: price policies
    # cannot change random draws of buyers who remain in both trajectories.
    rng = np.random.default_rng([seed, t, WEEKLY_STREAM])
    m = len(active)
    order_key = rng.random(m)
    choice_u = rng.random(m)
    exit_u = rng.random(m)
    active |= buyers.arrival == t
    portfolio = np.column_stack([price, market.area, market.location])
    comp = market.competitors.copy()
    comp[:, 0] *= market.index[t] / market.index[0]
    idx = np.flatnonzero(active)
    purchases = exits = competitor_sales = 0
    for buyer in idx[np.argsort(order_key[idx])]:
        ranking = buyers.ranking[buyer]
        eligible = (
            (sold_at[ranking] < 0)
            & (price[ranking] * market.area[ranking] <= buyers.budget[buyer])
            & (np.abs(market.location[ranking] - refs[buyer, 2]) <= p.segment_tolerance)
        )
        offers = ranking[eligible][: p.consideration_size]
        competitors = np.flatnonzero(
            (comp[:, 0] * comp[:, 1] <= buyers.budget[buyer])
            & (np.abs(comp[:, 2] - refs[buyer, 2]) <= p.segment_tolerance)
        )
        lam = 1.0 if linear else buyers.loss_aversion[buyer]
        own_utility = utility(
            portfolio[offers], refs[buyer], buyers.weights[buyer], lam, alpha
        )
        competitor_utility = utility(
            comp[competitors], refs[buyer], buyers.weights[buyer], lam, alpha
        ) + np.log(market.competitor_sizes[competitors])
        wait = (
            p.wait_utility
            - p.urgency * (t - buyers.arrival[buyer]) / buyers.patience[buyer]
        )
        choice = _choose(np.r_[own_utility, competitor_utility, wait], choice_u[buyer])
        if choice < len(offers):
            sold_at[offers[choice]] = t
            sale_price[offers[choice]] = price[offers[choice]]
            active[buyer] = False
            purchases += 1
        elif choice < len(offers) + len(competitors):
            active[buyer] = False
            competitor_sales += 1
        elif exit_u[buyer] < 1 / buyers.patience[buyer]:
            active[buyer] = False
            exits += 1
        else:
            observed = np.r_[price[offers], comp[competitors, 0]]
            if len(observed):
                refs[buyer, 0] += p.reference_learning * (
                    np.median(observed) - refs[buyer, 0]
                )
    return purchases, competitor_sales, exits
