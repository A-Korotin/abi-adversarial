"""Constrained market-parameter vector for future SBI (not a trained posterior).

13 free coordinates including two budget parameters and reference learning.
Provide known budget parameters externally or fix learning if not identifiable.
"""
from dataclasses import replace

import numpy as np

from abi.sales import Market

NAMES = ("log_arrivals", "log_budget_median", "log_budget_std", "log_patience_minus_one",
         "wait_utility", "log_urgency", "weight_logratio_price", "weight_logratio_area",
         "log_weight_concentration", "log_lambda_median", "log_lambda_std",
         "log_reference_std", "logit_reference_learning")


def encode(market: Market) -> np.ndarray:
    p, q = market.population, market.prospect
    log = lambda x: np.log(max(float(x), 1e-8))
    eta = np.clip(p.reference_learning, 1e-8, 1 - 1e-8)
    return np.array([log(p.arrivals), log(p.budget_median), log(p.budget_log_std),
                     log(p.patience_mean - 1), p.wait_utility, log(p.urgency),
                     log(p.weight_mean[0] / p.weight_mean[2]), log(p.weight_mean[1] / p.weight_mean[2]),
                     log(p.weight_concentration), log(q.lambda_median), log(q.lambda_log_std),
                     log(p.reference_log_std), np.log(eta / (1 - eta))])


def decode(market: Market, vector) :
    x = np.asarray(vector, float)
    if x.shape != (len(NAMES),) or not np.all(np.isfinite(x)):
        raise ValueError("Invalid parameter vector")
    exp = lambda y: float(np.exp(np.clip(y, -30, 30)))
    w = np.r_[x[6:8], 0.]
    w = np.exp(w - w.max())
    w /= w.sum()
    p = replace(market.population, arrivals=exp(x[0]), budget_median=exp(x[1]),
                budget_log_std=exp(x[2]), patience_mean=1 + exp(x[3]), wait_utility=float(x[4]),
                urgency=exp(x[5]), weight_mean=tuple(w), weight_concentration=exp(x[8]),
                reference_log_std=exp(x[11]), reference_learning=1 / (1 + exp(-x[12])))
    q = replace(market.prospect, lambda_median=exp(x[9]), lambda_log_std=exp(x[10]))
    return replace(market, population=p, prospect=q)
