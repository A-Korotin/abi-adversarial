"""Regression checks for the compiled sequential sales kernel."""

from dataclasses import replace

import numpy as np
import pytest

from abi.sales import BuyerPopulation, synthetic_market
from abi.sales.kernel import _choose, _choose_purchase, _utility, step
from abi.sales.meanfield import _purchase_shares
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


@pytest.mark.parametrize("count", [1, 2, 8, 14])
def test_purchase_readiness_invariant_to_identical_offers(count):
    # Equal quality and wait utility: a 50/50 buy-vs-wait decision,
    # regardless of how many identical listings happen to be available.
    assert _choose_purchase(np.zeros(count), float(count), 0.0, 0.49) < count
    assert _choose_purchase(np.zeros(count), float(count), 0.0, 0.5) == count


def test_purchase_readiness_cluster_weights_and_empty_market():
    # One own listing plus a cluster containing six equal-quality competitors.
    # Conditional on purchase p(own)=1/7, p(competitor)=6/7; p(buy)=1/2.
    logits = np.array([0.0, np.log(6.0)])
    assert _choose_purchase(logits.copy(), 7.0, 0.0, 0.01) == 0
    assert _choose_purchase(logits.copy(), 7.0, 0.0, 0.2) == 1
    assert _choose_purchase(logits.copy(), 7.0, 0.0, 0.51) == 2
    assert _choose_purchase(np.empty(0), 0.0, -1000.0, 0.0) == 0
    # Stable even for extreme utility differences.
    assert _choose_purchase(np.array([1000.0]), 1.0, -1000.0, 0.99) == 0


def test_expected_flow_gate_matches_equal_offer_case():
    own = np.ones((1, 8))
    competitor = np.array([[3.0, 2.0, 1.0]])
    own_share, competitor_share = _purchase_shares(
        own, competitor, np.array([14.0]), np.ones(1), np
    )
    np.testing.assert_allclose(own_share, 1 / 28)
    np.testing.assert_allclose(competitor_share, 6 / 28)
    assert (own_share.sum() + competitor_share[0]) == pytest.approx(0.5)
    # A nearly unaffordable fractional offer cannot cause a 50% purchase rate.
    own_share, competitor_share = _purchase_shares(
        np.array([[1e-10]]), np.zeros((1, 1)), np.array([1e-10]), np.ones(1), np
    )
    assert own_share[0, 0] < 1e-9
    assert competitor_share[0] == 0


def test_wait_utility_and_urgency_shift_purchase_threshold():
    # At arrival (age=0), a buyer can wait. At a later age the same draw
    # switches to buying when the outside utility has declined.
    assert _choose_purchase(np.array([0.0]), 1.0, 1.0, 0.4) == 1
    assert _choose_purchase(np.array([0.0]), 1.0, -1.0, 0.4) == 0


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
