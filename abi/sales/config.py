"""Shared configuration for a primary-market (developer) sales model.

Money units must be consistent. Price/index are currency per unit area,
budget is total purchasing power, location is a positive quality score.
"""
from dataclasses import dataclass, field
import numpy as np


@dataclass(frozen=True)
class BuyerPopulation:
    arrivals: float = 6.0
    budget_median: float = 85_000.0
    budget_log_std: float = 0.35
    patience_mean: float = 8.0
    wait_utility: float = 0.0
    urgency: float = 1.0
    weight_mean: tuple = (0.50, 0.25, 0.25)
    weight_concentration: float = 12.0
    reference_log_std: float = 0.15
    reference_learning: float = 0.10
    desired_area: float = 55.0
    desired_location: float = 0.65
    segment_tolerance: float = 0.35
    consideration_size: int = 8

    def __post_init__(self):
        if not np.all(np.isfinite([self.arrivals, self.budget_median, self.budget_log_std,
            self.patience_mean, self.wait_utility, self.urgency, self.weight_concentration,
            self.reference_log_std, self.reference_learning, self.desired_area,
            self.desired_location, self.segment_tolerance])):
            raise ValueError("Non-finite buyer parameters")
        if min(self.arrivals, self.budget_median, self.weight_concentration,
               self.desired_area, self.desired_location) <= 0 or self.patience_mean < 1:
            raise ValueError("Positive arrival, budget, weight concentration, reference; patience >=1")
        if min(self.budget_log_std, self.reference_log_std, self.urgency, self.segment_tolerance) < 0:
            raise ValueError("Negative scale")
        if not 0 <= self.reference_learning <= 1 or self.consideration_size < 1:
            raise ValueError("Invalid reference learning or consideration size")
        w = np.asarray(self.weight_mean)
        if w.shape != (3,) or not np.all(np.isfinite(w)) or np.any(w <= 0) or not np.isclose(w.sum(), 1):
            raise ValueError("weight_mean must be three positive weights summing to one")


@dataclass(frozen=True)
class ProspectParams:
    alpha: float = 0.88
    lambda_median: float = 2.25
    lambda_log_std: float = 0.25

    def __post_init__(self):
        if not np.all(np.isfinite([self.alpha, self.lambda_median, self.lambda_log_std])) or not (
            0 < self.alpha <= 1 and self.lambda_median > 0 and self.lambda_log_std >= 0):
            raise ValueError("Invalid prospect parameters")


@dataclass(frozen=True)
class Market:
    area: np.ndarray
    location: np.ndarray
    index: np.ndarray  # weekly market price per unit area
    competitors: np.ndarray  # (C, 3): price per area at week 0, area, location
    competitor_sizes: np.ndarray
    population: BuyerPopulation = field(default_factory=BuyerPopulation)
    prospect: ProspectParams = field(default_factory=ProspectParams)
    arrival_multiplier: np.ndarray | None = None  # optional exogenous seasonality
    budget_multiplier: np.ndarray | None = None  # optional mortgage/affordability scenario

    def __post_init__(self):
        for name in ("area", "location", "index", "competitors", "competitor_sizes"):
            a = np.array(getattr(self, name), dtype=float, copy=True)
            if np.any(~np.isfinite(a)) or np.any(a <= 0):
                raise ValueError(f"{name} must be finite and positive")
            a.setflags(write=False)
            object.__setattr__(self, name, a)
        if self.area.ndim != 1 or self.area.size == 0 or self.location.shape != self.area.shape:
            raise ValueError("Invalid portfolio shapes")
        if self.index.ndim != 1 or not self.index.size:
            raise ValueError("Invalid market index")
        if self.competitors.ndim != 2 or self.competitors.shape[1] != 3 or self.competitor_sizes.shape != (len(self.competitors),):
            raise ValueError("Invalid competitor shapes")
        for name in ("arrival_multiplier", "budget_multiplier"):
            a = getattr(self, name)
            a = np.ones(self.T) if a is None else np.array(a, dtype=float, copy=True)
            if a.shape != (self.T,) or np.any(~np.isfinite(a)) or np.any(a <= 0):
                raise ValueError(f"Invalid {name}")
            a.setflags(write=False)
            object.__setattr__(self, name, a)

    @property
    def T(self):
        return len(self.index)

    @property
    def N(self):
        return len(self.area)


def synthetic_market(n=60, T=52, seed=0, population=None, prospect=None) -> Market:
    rng = np.random.default_rng(seed)
    return Market(rng.uniform(35, 85, n), rng.uniform(0.35, 0.95, n),
                  np.full(T, 1200.0),
                  np.array([[1050., 45., .45], [1250., 60., .65], [1500., 75., .85]]),
                  np.array([3., 2., 1.]), population or BuyerPopulation(), prospect or ProspectParams())
