"""Regression checks for the compiled sequential sales kernel."""

from dataclasses import replace

import numpy as np
import pytest

from abi.sales import BuyerPopulation, synthetic_market
from abi.sales.kernel import _choose, _utility, step
from abi.sales.population import generate
from abi.sales.prospect import utility


@pytest.mark.parametrize("alpha,lam", [(0.88, 2.25), (1.0, 1.0)])
def test_scalar_utility_matches_prospect(alpha, lam):
    refs = np.array([1200.0, 55.0, 0.65])
    weights = np.array([0.5, 0.25, 0.25])
    offers = np.array([[950, 42, 0.75], [1300, 70, 0.5], refs])
    expected = utility(offers, refs, weights, lam, alpha)
    actual = [_utility(row, refs, weights, lam, alpha) for row in offers]
    np.testing.assert_allclose(actual, expected, rtol=1e-13)


def test_logit_boundary_selects_next_option():
    assert _choose(np.array([1000.0, 1000.0]), 0.5) == 1
    assert _choose(np.array([1000.0, 1000.0]), 0.49) == 0


def test_waiting_updates_reference_from_shortlist_only():
    population = BuyerPopulation(
        consideration_size=2, wait_utility=1000.0, reference_learning=0.5,
        segment_tolerance=2.0,
    )
    market = replace(
        synthetic_market(4, 1, population=population),
        competitors=np.empty((0, 3)),
        competitor_sizes=np.empty(0),
    )
    buyers = generate(market, representatives=1)
    buyers.ranking[0] = [0, 1, 2, 3]
    buyers.budget[0] = 1e9
    buyers.patience[0] = 1e9
    refs = buyers.refs.copy()
    refs[0, 0] = 1200
    active = np.zeros(1, dtype=bool)
    sold_at = np.array([0, -1, -1, -1])
    price = np.array([700.0, 900.0, 1100.0, 1500.0])
    flows = step(market, buyers, 0, price, refs, active, sold_at, np.zeros(4), 0)
    assert flows == (0, 0, 0)
    assert active[0]
    assert refs[0, 0] == 1100
