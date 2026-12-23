"""Expected-flow approximation of sales ABM.

Finite representative cohorts with expected Poisson mass. Soft affordability,
fractional consideration sets, simultaneous demand and capacity rationing.
Reference learning uses a weighted mean (not the ABM median). Rejected
demand returns to waiting. NumPy reference backend and optional JAX backend.
"""

import numpy as np

from .config import Market
from .objectives import DEFAULT_OBJECTIVE, SalesObjective, portfolio_value
from .policy import DIM, PolicyParameters, initial_theta, prices
from .population import generate
from .prospect import utility
from .search import minimize_gradient

DEFAULT_REPRESENTATIVES = 8
UTILITY_SMOOTHING = 1e-3
LOG_WEIGHT_LIMIT = 50.0
MIN_CHOICE_WEIGHT = 1e-20
MIN_STOCK = 1e-9
MIN_FLOW = 1e-12
MIN_OBSERVATION = 1e-10


def _affordability(budget, cost, softness, xp):
    """Smooth budget gate for every buyer-offer pair (M,K)."""
    relative = (budget[:, None] - cost[None, :]) / budget[:, None]
    return 0.5 * (1 + xp.tanh(relative / (2 * softness)))


def _consideration(available, rank, inverse_rank, limit, xp):
    """Truncate cumulative available mass in buyer preference order."""
    ranked = xp.take_along_axis(available, rank, axis=1)
    previous = xp.cumsum(ranked, axis=1) - ranked
    included = xp.minimum(ranked, xp.maximum(0.0, limit - previous))
    return xp.take_along_axis(included, inverse_rank, axis=1)


def _choice_weight(utility, xp):
    return xp.exp(xp.clip(utility, -LOG_WEIGHT_LIMIT, LOG_WEIGHT_LIMIT))


def _purchase_shares(own_weight, competitor_weight, offer_mass, wait_weight, xp):
    """Expected-flow counterpart of kernel._choose_purchase.

    Normalizing the buy tier by available offer mass prevents duplicated
    identical listings from mechanically increasing readiness to buy. With
    fractional availability below one unit, keep a unit-sized waiting tier so
    a vanishingly affordable listing cannot receive nonvanishing demand.
    """
    denominator = xp.maximum(
        own_weight.sum(1)
        + competitor_weight.sum(1)
        + xp.maximum(offer_mass, 1.0) * wait_weight,
        MIN_CHOICE_WEIGHT,
    )
    return own_weight / denominator[:, None], competitor_weight.sum(1) / denominator


def _static(market, seed, representatives, xp):
    b = generate(market, seed, representatives)
    return {
        k: xp.asarray(v)
        for k, v in {
            "arrival": b.arrival,
            "budget": b.budget,
            "refs": b.refs,
            "weights": b.weights,
            "lam": b.loss_aversion,
            "patience": b.patience,
            "mass": b.mass,
            "rank": b.ranking,
            "inv_rank": np.argsort(b.ranking, axis=1),
            "area": market.area,
            "loc": market.location,
            "comp": market.competitors,
            "sizes": market.competitor_sizes,
            "index": market.index,
        }.items()
    }


def _run(market: Market, theta, st, xp, linear=False, scan=None, budget_softness=0.015):
    p = market.population
    alpha = 1.0 if linear else market.prospect.alpha
    lam = xp.ones_like(st["lam"]) if linear else st["lam"]
    area, loc = st["area"], st["loc"]
    init = (
        xp.ones_like(area),
        xp.zeros_like(st["mass"]),
        st["refs"][:, 0],
        xp.zeros_like(area),
        xp.zeros_like(area),
        xp.zeros_like(area),
    )
    start = prices(theta, area, loc, 1.0, 0.0, st["index"][0], market.pricing, xp)

    def step(state, t):
        stock, active, refprice, revenue, sold_time, discount = state
        active = active + (st["arrival"] == t) * st["mass"]
        price = prices(
            theta, area, loc, xp.mean(stock), t, st["index"][t], market.pricing, xp
        )
        comp = st["comp"] * xp.stack(
            [st["index"][t] / st["index"][0], xp.asarray(1.0), xp.asarray(1.0)]
        )
        opts = xp.stack([price, area, loc], axis=1)
        refs = xp.stack([refprice, st["refs"][:, 1], st["refs"][:, 2]], axis=1)
        available = (
            _affordability(st["budget"], price * area, budget_softness, xp)
            * stock[None, :]
            * (xp.abs(loc[None, :] - refs[:, 2, None]) <= p.segment_tolerance)
        )
        available = _consideration(
            available, st["rank"], st["inv_rank"], p.consideration_size, xp
        )
        competitor_available = _affordability(
            st["budget"], comp[:, 0] * comp[:, 1], budget_softness, xp
        ) * (xp.abs(comp[None, :, 2] - refs[:, 2, None]) <= p.segment_tolerance)
        own_utility = utility(
            opts[None, :, :],
            refs[:, None, :],
            st["weights"][:, None, :],
            lam[:, None, None],
            alpha,
            xp,
            smooth=UTILITY_SMOOTHING,
        )
        competitor_utility = utility(
            comp[None, :, :],
            refs[:, None, :],
            st["weights"][:, None, :],
            lam[:, None, None],
            alpha,
            xp,
            smooth=UTILITY_SMOOTHING,
        )
        wait = (
            p.wait_utility
            - p.urgency * xp.maximum(0, t - st["arrival"]) / st["patience"]
        )
        own_weight = available * _choice_weight(own_utility, xp)
        competitor_weight = (
            competitor_available * st["sizes"] * _choice_weight(competitor_utility, xp)
        )
        wait_weight = _choice_weight(wait, xp)
        offer_mass = available.sum(1) + (competitor_available * st["sizes"]).sum(1)
        own_share, competitor_share = _purchase_shares(
            own_weight, competitor_weight, offer_mass, wait_weight, xp
        )
        demand = active[:, None] * own_share
        total_demand = demand.sum(0)
        # Poisson acceptance approximation: bounded by vacancy and demand.
        sold = stock * (-xp.expm1(-total_demand / xp.maximum(stock, MIN_STOCK)))
        share = sold / xp.maximum(total_demand, MIN_FLOW)
        accepted = (demand * share[None, :]).sum(1)
        comp_sales = active * competitor_share
        waiting = xp.maximum(0.0, active - accepted - comp_sales)
        active = waiting * (1 - 1 / st["patience"])
        observed_weight = available.sum(1) + competitor_available.sum(1)
        observed = (available @ price + competitor_available @ comp[:, 0]) / xp.maximum(
            observed_weight, MIN_FLOW
        )
        refprice = refprice + p.reference_learning * (observed - refprice) * (
            observed_weight > MIN_OBSERVATION
        ) * (active > 0)
        stock = xp.maximum(0.0, stock - sold)
        revenue = revenue + sold * price * area
        sold_time = sold_time + sold * (t + 1)
        discount = discount + sold * (1 - price / start)
        return (stock, active, refprice, revenue, sold_time, discount), 1 - xp.mean(
            stock
        )

    if scan is None:
        state = init
        history = []
        for t in range(market.T):
            state, h = step(state, t)
            history.append(h)
        history = xp.stack(history)
    else:
        state, history = scan(step, init, xp.arange(market.T))
    stock, active, _, rev, exposure, discount = state
    sold = 1 - stock
    return {
        "sold_share": xp.mean(sold),
        "revenue": xp.sum(rev),
        "mean_price_m2": xp.sum(rev) / xp.maximum(xp.sum(sold * area), MIN_STOCK),
        "mean_exposure": xp.mean(exposure + stock * market.T),
        "mean_discount": xp.sum(discount) / xp.maximum(xp.sum(sold), MIN_STOCK),
        "sold_history": history,
        "active_buyers": xp.sum(active),
    }


def simulate_meanfield(
    market: Market,
    theta=None,
    seed: int = 0,
    representatives: int = DEFAULT_REPRESENTATIVES,
    linear: bool = False,
    backend: str = "numpy",
) -> dict:
    """Simulate expected flows with a concrete or traced policy vector."""
    theta = initial_theta() if theta is None else theta
    if backend == "numpy":
        PolicyParameters.from_vector(theta)
        return _run(
            market,
            np.asarray(theta),
            _static(market, seed, representatives, np),
            np,
            linear,
        )
    if backend == "jax":
        import jax
        import jax.numpy as jnp

        theta = jnp.asarray(theta)
        if theta.shape != (DIM,):
            raise ValueError(f"Expected {DIM} policy parameters")
        return _run(
            market,
            theta,
            _static(market, seed, representatives, jnp),
            jnp,
            linear,
            jax.lax.scan,
        )
    raise ValueError("backend must be numpy or jax")


def optimize_gradient(
    market: Market,
    seed: int = 0,
    representatives: int = DEFAULT_REPRESENTATIVES,
    steps: int = 100,
    lr: float = 0.05,
    target: float = DEFAULT_OBJECTIVE.target,
    penalty: float = DEFAULT_OBJECTIVE.penalty,
) -> np.ndarray:
    """Optional JAX Adam; expected sold-share penalty, not a chance guarantee."""
    import jax
    import jax.numpy as jnp

    st = _static(market, seed, representatives, jnp)
    scale = portfolio_value(market)
    objective = SalesObjective(target, penalty)

    def loss(theta):
        r = _run(market, theta, st, jnp, False, jax.lax.scan)
        return objective.smooth(r, scale, jax.nn.softplus)

    value_and_grad = jax.jit(jax.value_and_grad(loss))

    def gradient(theta):
        return value_and_grad(theta)[1]

    return np.asarray(minimize_gradient(gradient, initial_theta(), steps, lr, jnp))
