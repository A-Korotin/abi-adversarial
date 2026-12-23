"""One market step: hard budget constraints and exclusive irreversible sales."""

import numpy as np
from numba import njit

from .config import Market
from .population import Buyers
from .prospect import DIRECTIONS

WEEKLY_STREAM = 172


@njit(cache=True)
def _utility(features, refs, weights, lam, alpha):
    """Scalar equivalent of prospect.utility without mean-field smoothing."""
    total = 0.0
    for j in range(3):
        d = np.log(features[j] / refs[j]) * DIRECTIONS[j]
        magnitude = abs(d) if alpha == 1.0 else abs(d) ** alpha
        total += weights[j] * (magnitude if d >= 0 else -lam * magnitude)
    return total


@njit(cache=True)
def _choose(utilities, uniform):
    """Stabilized logit, reusing the utility buffer for the cumulative weights."""
    peak = utilities.max()
    total = 0.0
    for i in range(len(utilities)):
        total += np.exp(utilities[i] - peak)
        utilities[i] = total
    threshold = uniform * total
    for i in range(len(utilities) - 1):
        if utilities[i] > threshold:
            return i
    return len(utilities) - 1


@njit(cache=True)
def _choose_purchase(utilities, offer_mass, wait_utility, uniform):
    """Choose wait or buy, then a concrete listing conditional on buying.

    The buy tier uses the log of the *mean* choice weight per available unit
    (not the sum). Thus cloning identical offers strengthens neither the buy
    tier nor the alternative to waiting. Competitor cluster sizes remain
    weights for the conditional listing choice. Return len(utilities) to wait.
    A minimum mass of one also handles fractional competitor weights.
    """
    n = len(utilities)
    if n == 0:
        return n
    peak = max(utilities.max(), wait_utility)
    buy_weight = np.exp(utilities - peak).sum() / max(1.0, offer_mass)
    probability = buy_weight / (buy_weight + np.exp(wait_utility - peak))
    if uniform >= probability:
        return n
    # Conditional on U < probability, U / probability is uniform on [0, 1).
    # One random draw preserves the common-random-number stream per buyer.
    return _choose(utilities, uniform / probability)


@njit(cache=True)
def _process_buyers(
    t, order, choice_u, exit_u, portfolio, comp, log_sizes,
    traits, state, params, linear, available,
):
    arrival, budget, weights, loss_aversion, patience, ranking = traits
    refs, active, sold_at, sale_price = state
    limit, tolerance, wait_utility, urgency, learning, alpha = params

    # Only the populated prefixes are read. Reuse these buffers across buyers.
    offers = np.empty(limit, dtype=np.intp)
    observed = np.empty(limit + len(comp))
    utilities = np.empty(len(observed))
    purchases = exits = competitor_sales = 0
    # Order matters: each sale immediately changes the next buyer's options.
    for buyer in order:
        ref = refs[buyer]
        lam = 1.0 if linear else loss_aversion[buyer]
        n = 0
        for unit in ranking[buyer]:
            if sold_at[unit] >= 0 or not available[unit]:
                continue
            offer = portfolio[unit]
            if (
                offer[0] * offer[1] <= budget[buyer]
                and abs(offer[2] - ref[2]) <= tolerance
            ):
                offers[n] = unit
                observed[n] = offer[0]
                utilities[n] = _utility(offer, ref, weights[buyer], lam, alpha)
                n += 1
                if n == limit:
                    break
        own = n
        offer_mass = float(own)
        for j in range(len(comp)):
            offer = comp[j]
            if (
                offer[0] * offer[1] <= budget[buyer]
                and abs(offer[2] - ref[2]) <= tolerance
            ):
                observed[n] = offer[0]
                utilities[n] = (
                    _utility(offer, ref, weights[buyer], lam, alpha) + log_sizes[j]
                )
                offer_mass += np.exp(log_sizes[j])
                n += 1

        waiting_value = wait_utility - urgency * (t - arrival[buyer]) / patience[buyer]
        choice = _choose_purchase(utilities[:n], offer_mass, waiting_value, choice_u[buyer])
        if choice < own:
            unit = offers[choice]
            sold_at[unit] = t
            sale_price[unit] = observed[choice]
            active[buyer] = False
            purchases += 1
        elif choice < n:
            active[buyer] = False
            competitor_sales += 1
        elif exit_u[buyer] < 1 / patience[buyer]:
            active[buyer] = False
            exits += 1
        elif n:
            ref[0] += learning * (np.median(observed[:n]) - ref[0])
    return purchases, competitor_sales, exits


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
    available: np.ndarray | None = None,
) -> tuple[int, int, int]:
    """Mutate buyer and sale arrays in place, returning three weekly flow counts."""
    if available is None:
        available = np.ones(market.N, dtype=bool)
    elif available.shape != (market.N,) or available.dtype != np.bool_:
        raise ValueError("available must be a Boolean mask of length N")
    active |= buyers.arrival == t
    idx = np.flatnonzero(active)
    if not len(idx):
        return 0, 0, 0
    p = market.population
    alpha = 1.0 if linear else market.prospect.alpha
    # Per-week independent streams with fixed buyer-index keys: price policies
    # cannot change random draws of buyers who remain in both trajectories.
    rng = np.random.default_rng([seed, t, WEEKLY_STREAM])
    m = len(active)
    order_key, choice_u, exit_u = rng.random((3, m))
    portfolio = np.column_stack([price, market.area, market.location])
    comp = market.competitors.copy()
    comp[:, 0] *= market.index[t] / market.index[0]
    return _process_buyers(
        t,
        idx[np.argsort(order_key[idx])],
        choice_u,
        exit_u,
        portfolio,
        comp,
        np.log(market.competitor_sizes),
        (
            buyers.arrival,
            buyers.budget,
            buyers.weights,
            buyers.loss_aversion,
            buyers.patience,
            buyers.ranking,
        ),
        (refs, active, sold_at, sale_price),
        (
            int(min(p.consideration_size, market.N)),
            p.segment_tolerance,
            p.wait_utility,
            p.urgency,
            p.reference_learning,
            alpha,
        ),
        linear,
        available,
    )
