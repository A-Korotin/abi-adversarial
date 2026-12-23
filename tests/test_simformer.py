from dataclasses import replace

import numpy as np
import pytest

from abi.sales import simulate, synthetic_market
from abi.sales.calibration import decode, encode
from abi.sales.policy import initial_theta
from abi.simformer import Model, PHI, THETA, X, fit, generate, observations
from abi.simformer.data import RADIUS, X_NAMES
from abi.sales.metrics import summarize


def test_sales_rows():
    market = synthetic_market(n=12, T=8)
    rows = generate(market, 4, seed=7)
    np.testing.assert_array_equal(rows, generate(market, 4, seed=7))
    assert np.all(np.abs(rows[:, PHI] - encode(market)) <= RADIUS)
    assert np.all(np.diff(rows[:, X[:3]], axis=1) >= 0)
    empty_market = replace(market, population=replace(
        market.population, budget_median=1.0, budget_log_std=0.0
    ))
    np.testing.assert_array_equal(observations(simulate(empty_market)), np.zeros(len(X_NAMES)))


def test_observations_distinguish_sales_composition():
    market = replace(synthetic_market(n=4, T=4),
                     area=np.array([40., 50., 60., 70.]),
                     location=np.array([.3, .9, .9, .3]))
    # Identical sales curves, sold area, revenue, price/m² and mean ticket;
    # but two completely different location segments sold.
    history = np.array([.25, .5, .5, .5])
    start_price = np.full(4, 1200.0)
    a = summarize(market, np.array([0, -1, -1, 1]),
                  np.array([1200., 0., 0., 1200.]), start_price, history)
    b = summarize(market, np.array([-1, 0, 1, -1]),
                  np.array([0., 1200., 1200., 0.]), start_price, history)
    x, y = observations(a), observations(b)
    np.testing.assert_array_equal(x[:5], y[:5])
    idx = X_NAMES.index("location_sellthrough_gap")
    assert x[idx] == -1.0 and y[idx] == 1.0
    assert x[X_NAMES.index("median_ticket")] == y[X_NAMES.index("median_ticket")]


def test_observations_homogeneous_one_listing():
    market = synthetic_market(n=1, T=1)
    result = summarize(market, np.array([0]), np.array([1200.]),
                       np.array([1200.]), np.array([1.]))
    x = observations(result)
    assert np.isfinite(x).all()
    np.testing.assert_array_equal(x[5:8], [0, 0, 0])
    assert x[8] == pytest.approx(market.area[0] * 1200)


@pytest.fixture(scope="module")
def trained_model():
    market = synthetic_market(n=10, T=5, seed=11)
    rows = generate(market, 8)
    return fit(market, rows, steps=2, batch_size=4, width=8, depth=1)


def test_train_restore_and_calibrate(tmp_path, trained_model):
    model = trained_model
    market = model.market
    path = tmp_path / "resources" / "model.msgpack"
    model.save(path)
    restored = Model.load(path)
    theta = initial_theta()
    result = simulate(market, theta, seed=22)
    posterior = restored.posterior(theta, result, n=4, steps=5)
    assert posterior.shape == (4, len(PHI))
    assert np.all(np.abs(posterior - encode(market)) <= RADIUS + 1e-10)
    np.testing.assert_allclose(
        posterior, model.posterior(theta, observations(result), n=4, steps=5)
    )
    calibrated = restored.calibrate(theta, result, n=4, steps=5)
    np.testing.assert_allclose(encode(calibrated), posterior.mean(0))
    np.testing.assert_array_equal(calibrated.area, market.area)
    assert np.isfinite(observations(simulate(calibrated, theta))).all()


def test_model_conditioning(trained_model):
    model = trained_model
    rows = generate(model.market, 2)
    fixed = np.r_[THETA, X]
    result = model.sample(rows, fixed, 2, steps=5)
    np.testing.assert_array_equal(result[:, fixed], rows[:, fixed])
    rows[:, PHI] = np.nan
    np.testing.assert_allclose(model.sample(rows, fixed, 2, steps=5), result)
    decode(model.market, result[0, PHI])
    guided = model.sample(result, PHI, 2, steps=5, guide={"sold_share": (0.8, 1)})
    np.testing.assert_array_equal(guided[:, PHI], result[:, PHI])
    assert np.isfinite(guided).all()
    with pytest.raises(ValueError):
        model.sample(rows, fixed, 2, guide={"sold_share": (0.8, 1)})
    with pytest.raises(ValueError, match="horizon"):
        model.posterior(initial_theta(), {"sold_history": [0.5]})
    with pytest.raises(ValueError, match="prior"):
        model.posterior(np.full(5, 10), rows[0, X])
