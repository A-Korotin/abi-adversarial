"""Constrained market-parameter vector for future SBI (not a trained posterior).

13 free coordinates including two budget parameters and reference learning.
Provide known budget parameters externally or fix learning if not identifiable.
"""

from dataclasses import replace
from typing import NamedTuple

import numpy as np
from numpy.typing import ArrayLike

from .config import Market

TRANSFORM_FLOOR = 1e-8
EXP_LIMIT = 30


class CalibrationVector(NamedTuple):
    """SBI coordinates in serialized order. Location is the weight reference."""

    log_arrivals: float
    log_budget_median: float
    log_budget_std: float
    log_patience_minus_one: float
    wait_utility: float
    log_urgency: float
    weight_logratio_price: float
    weight_logratio_area: float
    log_weight_concentration: float
    log_lambda_median: float
    log_lambda_std: float
    log_reference_std: float
    logit_reference_learning: float


NAMES = CalibrationVector._fields


def _log(x: float) -> float:
    return np.log(max(float(x), TRANSFORM_FLOOR))


def _exp(y: float) -> float:
    return float(np.exp(np.clip(y, -EXP_LIMIT, EXP_LIMIT)))


def encode(market: Market) -> np.ndarray:
    """Map market to finite coordinates, approximating boundary values."""
    p, q = market.population, market.prospect
    price, area, location = p.weight_mean
    eta = np.clip(p.reference_learning, TRANSFORM_FLOOR, 1 - TRANSFORM_FLOOR)
    return np.asarray(
        CalibrationVector(
            log_arrivals=_log(p.arrivals),
            log_budget_median=_log(p.budget_median),
            log_budget_std=_log(p.budget_log_std),
            log_patience_minus_one=_log(p.patience_mean - 1),
            wait_utility=p.wait_utility,
            log_urgency=_log(p.urgency),
            weight_logratio_price=_log(price / location),
            weight_logratio_area=_log(area / location),
            log_weight_concentration=_log(p.weight_concentration),
            log_lambda_median=_log(q.lambda_median),
            log_lambda_std=_log(q.lambda_log_std),
            log_reference_std=_log(p.reference_log_std),
            logit_reference_learning=np.log(eta / (1 - eta)),
        )
    )


def decode(market: Market, vector: ArrayLike) -> Market:
    """Replace calibrated fields only, preserving portfolio and scenario settings."""
    values = np.asarray(vector, float)
    if values.shape != (len(NAMES),) or not np.isfinite(values).all():
        raise ValueError(f"Expected {len(NAMES)} finite calibration coordinates")
    x = CalibrationVector(*values)
    w = np.array([x.weight_logratio_price, x.weight_logratio_area, 0.0])
    w = np.exp(w - w.max())
    w /= w.sum()
    p = replace(
        market.population,
        arrivals=_exp(x.log_arrivals),
        budget_median=_exp(x.log_budget_median),
        budget_log_std=_exp(x.log_budget_std),
        patience_mean=1 + _exp(x.log_patience_minus_one),
        wait_utility=float(x.wait_utility),
        urgency=_exp(x.log_urgency),
        weight_mean=tuple(w),
        weight_concentration=_exp(x.log_weight_concentration),
        reference_log_std=_exp(x.log_reference_std),
        reference_learning=1 / (1 + _exp(-x.logit_reference_learning)),
    )
    q = replace(
        market.prospect,
        lambda_median=_exp(x.log_lambda_median),
        lambda_log_std=_exp(x.log_lambda_std),
    )
    return replace(market, population=p, prospect=q)
