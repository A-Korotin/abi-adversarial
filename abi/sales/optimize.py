"""Derivative-free price-policy search on the actual stochastic simulator."""

from collections.abc import Callable, Iterable

import numpy as np

from .config import Market
from .objectives import DEFAULT_OBJECTIVE, SalesObjective, portfolio_value
from .policy import initial_theta
from .search import SEED_STOP, SearchConfig, minimize_es, replicate_stream
from .simulate import simulate

DEFAULT_SEARCH = SearchConfig()


def evaluate(
    market: Market,
    theta: np.ndarray,
    seeds: Iterable[int],
    target: float = DEFAULT_OBJECTIVE.target,
    linear: bool = False,
) -> dict[str, float]:
    """Aggregate independent runs, measuring feasibility in each run."""
    results = [simulate(market, theta, int(s), linear) for s in seeds]
    if not results:
        raise ValueError("at least one seed required")
    sold = np.array([r["sold_share"] for r in results])
    rev = np.array([r["revenue"] for r in results])
    return {
        "sold_share": float(sold.mean()),
        "revenue": float(rev.mean()),
        "feasible_frac": float(np.mean(sold >= target)),
        "mean_shortfall": float(np.maximum(0, target - sold).mean()),
        "mean_exposure": float(np.mean([r["mean_exposure"] for r in results])),
    }


def optimize(
    market: Market,
    iterations: int = DEFAULT_SEARCH.iterations,
    population: int = DEFAULT_SEARCH.population,
    seed: int = 0,
    target: float = DEFAULT_OBJECTIVE.target,
    penalty: float = DEFAULT_OBJECTIVE.penalty,
    train_replicates: int = DEFAULT_SEARCH.train_replicates,
    test_replicates: int = 16,
    sigma: float = DEFAULT_SEARCH.sigma,
    lr: float = DEFAULT_SEARCH.lr,
    *,
    objective: Callable[[dict[str, float], float], float] | None = None,
) -> dict:
    """Fit on common seeds and compare with initial policy on fresh paired seeds.

    Optional objective receives aggregate metrics and initial portfolio value.
    """
    config = SearchConfig(iterations, population, train_replicates, sigma, lr)
    if not isinstance(test_replicates, (int, np.integer)) or test_replicates < 1:
        raise ValueError("test_replicates must be a positive integer")
    default = SalesObjective(target, penalty)
    score = default.stochastic if objective is None else objective
    scale = portfolio_value(market)

    def loss(candidate: np.ndarray, seeds: np.ndarray) -> float:
        return score(evaluate(market, candidate, seeds, target), scale)

    initial = initial_theta()
    theta, history = minimize_es(loss, initial, config, seed)
    seeds = replicate_stream(seed, validation=True).integers(
        0, SEED_STOP, test_replicates
    )
    return {
        "theta": theta,
        "history": history,
        "test": evaluate(market, theta, seeds, target),
        "baseline": evaluate(market, initial, seeds, target),
    }
