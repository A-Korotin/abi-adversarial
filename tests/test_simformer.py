import numpy as np
import pytest

from abi.sales import simulate, synthetic_market
from abi.sales.calibration import decode, encode
from abi.sales.policy import initial_theta
from abi.simformer import Model, PHI, THETA, X, fit, generate, observations
from abi.simformer.data import RADIUS


def test_sales_rows():
    market = synthetic_market(n=12, T=8)
    rows = generate(market, 4, seed=7)
    np.testing.assert_array_equal(rows, generate(market, 4, seed=7))
    assert np.all(np.abs(rows[:, PHI] - encode(market)) <= RADIUS)
    assert np.all(np.diff(rows[:, X[:3]], axis=1) >= 0)
    empty = dict(sold_history=np.zeros(8), sold_share=0, revenue=0,
                 mean_price_m2=0, mean_exposure=8)
    np.testing.assert_array_equal(observations(empty), [0, 0, 0, 0, 0, 8])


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
