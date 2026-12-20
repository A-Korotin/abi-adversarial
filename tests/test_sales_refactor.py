"""Reference values from the original policy and unchanged working-tree kernels."""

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
    np.testing.assert_array_equal(result["sold_at"], [2, -1, 0, 0, 2, 3, 0, 1])
    np.testing.assert_array_equal(
        result["flows"],
        [[3, 2, 0], [1, 1, 1], [2, 3, 0], [1, 6, 0], [0, 9, 0], [0, 2, 1]],
    )
    assert result["active_buyers"] == 1
    assert result["revenue"] == pytest.approx(508890.1814157667, rel=1e-12)
    expected = simulate_meanfield(market, seed=12, representatives=3)
    np.testing.assert_allclose(
        expected["sold_history"],
        [
            0.3124589391369095,
            0.5622805067554542,
            0.7087587555884238,
            0.808748299069528,
            0.8419057937618483,
            0.9240563267315426,
        ],
        rtol=1e-12,
    )
    assert expected["revenue"] == pytest.approx(548983.6879972292, rel=1e-12)


def test_seeded_search():
    result = optimize(
        synthetic_market(8, 6, 13), 2, 4, 12, train_replicates=1, test_replicates=2
    )
    np.testing.assert_allclose(
        result["theta"],
        [
            -0.15632080399900683,
            -0.15984429112057985,
            -0.1454688274321771,
            -5.132649078257999,
            -5.158618917433226,
        ],
        rtol=1e-12,
    )
    np.testing.assert_allclose(
        result["history"], [-0.4314726040309609, 2.1553668667691843], rtol=1e-12
    )
    assert result["test"]["revenue"] == pytest.approx(572899.4675521146, rel=1e-12)
    assert result["baseline"]["revenue"] == pytest.approx(602263.0334361524, rel=1e-12)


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
