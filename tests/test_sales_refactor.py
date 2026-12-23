"""Seeded regression values for the two-stage purchase kernel and search."""

from dataclasses import replace

import numpy as np
import pytest

from abi.sales import PolicyParameters, PricingConfig, simulate, synthetic_market
from abi.sales.calibration import NAMES, decode, encode
from abi.sales.meanfield import optimize_gradient, simulate_meanfield
from abi.sales.optimize import optimize
from abi.sales.policy import prices
from abi.sales.search import SearchConfig, centered_ranks, minimize_es, mirrored_noise


def test_seeded_sales():
    market = synthetic_market(8, 6, 13)
    result = simulate(market, seed=12)
    np.testing.assert_array_equal(result["sold_at"], [2, 1, 4, 0, 0, 0, 3, 2])
    np.testing.assert_array_equal(
        result["flows"],
        [[3, 1, 0], [1, 2, 1], [2, 1, 0], [1, 3, 1], [1, 7, 3], [0, 2, 1]],
    )
    assert result["active_buyers"] == 3
    assert result["revenue"] == pytest.approx(602333.6946592606, rel=1e-12)
    expected = simulate_meanfield(market, seed=12, representatives=3)
    np.testing.assert_allclose(
        expected["sold_history"],
        [
            0.1870820715169379,
            0.4119249534373052,
            0.5757089106765911,
            0.7019796609176316,
            0.7735695394232321,
            0.8592089955645092,
        ],
        rtol=1e-12,
    )
    assert expected["revenue"] == pytest.approx(505380.04527105775, rel=1e-12)


def test_seeded_search():
    result = optimize(
        synthetic_market(8, 6, 13), 2, 4, 12, train_replicates=1, test_replicates=2
    )
    np.testing.assert_allclose(
        result["theta"],
        [
            -0.1497138103809214,
            -0.15614792013287332,
            -0.15976248693361217,
            -5.124786175885125,
            -5.158196235304462,
        ],
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        result["history"], [-0.7911877555419347, 2.932109410174777], rtol=1e-12
    )
    assert result["test"]["revenue"] == pytest.approx(573837.0514802875, rel=1e-12)
    assert result["baseline"]["revenue"] == pytest.approx(552821.2044421068, rel=1e-12)


def test_policy_and_calibration():
    policy = PolicyParameters(0.1, 0.2, 0.3, -1, -2)
    assert PolicyParameters.from_vector(policy.to_vector()) == policy
    config = PricingConfig(min_price_ratio=0.8, max_price_ratio=0.8)
    market = synthetic_market(8, 6, 13, pricing=config)
    for run in (simulate, simulate_meanfield):
        assert run(market, policy.to_vector())["mean_price_m2"] == pytest.approx(960.0)
    args = (policy, market.area, market.location, 0.4, 3, 1200.0)
    np.testing.assert_array_equal(prices(*args, np), prices(*args, xp=np))
    vector = encode(market) + np.linspace(-0.2, 0.2, len(NAMES))
    restored = decode(market, vector)
    np.testing.assert_allclose(encode(restored), vector, atol=1e-14)
    assert restored.pricing == config
    with pytest.raises(ValueError):
        replace(config, time_scale=0)
    with pytest.raises(ValueError):
        PolicyParameters.from_vector([1] * 4)


def test_generic_search():
    noise = mirrored_noise(np.random.default_rng(42), 6, 2)
    np.testing.assert_array_equal(noise[:3], -noise[3:])
    np.testing.assert_array_equal(centered_ranks(np.ones(6)), np.zeros(6))
    batches = []

    def loss(candidate, seeds):
        batches.append(seeds.copy())
        return 1.0

    initial = np.ones(2)
    theta, history = minimize_es(
        loss, initial, SearchConfig(iterations=2, population=4)
    )
    np.testing.assert_array_equal(theta, initial)
    assert history == [1.0, 1.0]
    assert all(np.array_equal(batch, batches[0]) for batch in batches[:4])
    assert not np.array_equal(batches[0], batches[4])
    with pytest.raises(ValueError):
        SearchConfig(sigma=0)


def test_gradient_optimizer():
    pytest.importorskip("jax")
    theta = optimize_gradient(synthetic_market(8, 6, 13), steps=2, representatives=3)
    assert theta.shape == (5,)
    assert np.isfinite(theta).all()
    assert not np.array_equal(theta, PolicyParameters().to_vector())
