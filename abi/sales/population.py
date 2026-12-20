"""Exogenous buyer cohorts; streams independent of price decisions (CRN)."""
from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class Buyers:
    arrival: np.ndarray
    budget: np.ndarray
    refs: np.ndarray
    weights: np.ndarray
    loss_aversion: np.ndarray
    patience: np.ndarray
    ranking: np.ndarray
    mass: np.ndarray


def generate(market, seed=0, representatives=None):
    p = market.population
    rng = np.random.default_rng(seed)
    expected = p.arrivals * market.arrival_multiplier
    if representatives is None:
        count = rng.poisson(expected)
        mass = np.ones(count.sum())
    else:
        if representatives < 1:
            raise ValueError("representatives must be positive")
        count = np.full(market.T, representatives, dtype=int)
        mass = np.repeat(expected / representatives, representatives)
    t = np.repeat(np.arange(market.T), count)
    m = len(t)
    budget = p.budget_median * np.exp(rng.normal(0, p.budget_log_std, m)) * market.budget_multiplier[t]
    refs = np.column_stack([
        market.index[t] * np.exp(rng.normal(0, p.reference_log_std, m)),
        p.desired_area * np.exp(rng.normal(0, .20, m)),
        np.clip(p.desired_location + rng.normal(0, .12, m), .05, 1.5)])
    weights = rng.dirichlet(np.array(p.weight_mean)*p.weight_concentration, size=m)
    lam = market.prospect.lambda_median * np.exp(rng.normal(0, market.prospect.lambda_log_std, m))
    patience = 1 + rng.exponential(p.patience_mean-1, m)
    # Area/location determine relevance; random tie-breaking, fixed across decisions.
    dist = np.abs(np.log(market.area[None,:] / refs[:,1,None])) + np.abs(market.location[None,:] - refs[:,2,None])
    ranking = np.argsort(dist + rng.uniform(0, .05, (m, market.N)), axis=1)
    return Buyers(t, budget, refs, weights, lam, patience, ranking, mass)
