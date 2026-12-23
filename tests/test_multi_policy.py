"""Small reproducibility and geometry checks for issue #13 experiment."""
import numpy as np
import pytest

from abi.experiments.multi_policy.design import (
    K, P, POLICIES, ExperimentConfig, flatten_panel, panel, panel_conditions,
    prior_markets, sensitivity, single_conditions, single_dataset,
)
from abi.experiments.multi_policy.geometry import analyze, spectrum, whitened_jacobian
from abi.simformer.data import X_NAMES


def test_panel_design_has_equal_simulation_budget_and_known_policy_order():
    phi = prior_markets(2, 1)
    obs = panel(phi, seed=3, workers=1)
    np.testing.assert_array_equal(obs, panel(phi, seed=3, workers=1))
    assert obs.shape == (2, K, len(X_NAMES))
    x, ids, y = flatten_panel(phi, obs)
    assert len(x) == 2 * K
    np.testing.assert_array_equal(x.reshape(2, K, P)[:, 0], phi)
    np.testing.assert_array_equal(ids.reshape(2, K), np.tile(np.arange(K), (2, 1)))
    np.testing.assert_array_equal(y.reshape(obs.shape), obs)
    np.testing.assert_array_equal(single_conditions(ids, y)[:, :5], POLICIES[ids])
    assert panel_conditions(obs).shape == (2, K * len(X_NAMES))
    independent = single_dataset(len(x), seed=7)
    assert independent[0].shape == x.shape
    assert independent[2].shape == y.shape
    assert len(np.unique(independent[0], axis=0)) == len(x)


def test_noise_whitening_and_joint_sensitivity():
    cfg = ExperimentConfig(train_markets=2, test_markets=2, sensitivity_replicates=2, workers=1)
    data = sensitivity(cfg)
    assert data.shape == (K, 2 * P + 1, 2, len(X_NAMES) + 1)
    result = analyze(data, cfg.radius_fraction)
    for variant, kpis in (("old", 6), ("new", len(X_NAMES))):
        assert np.asarray(result[variant]["combined"]["whitened"]).shape == (K * kpis, P)
        assert np.isfinite(result[variant]["combined"]["singular_values"]).all()
        assert result[variant]["combined"]["effective_rank_5pct"] <= P


def test_spectrum_distinguishes_rank_deficiency_and_joint_information():
    a = np.zeros((2, P))
    a[:, :2] = [[1., 1.], [2., 2.]]
    b = a.copy()
    b[:, 1] *= -1
    assert spectrum(a)["effective_rank_5pct"] == 1
    assert spectrum(np.vstack((a, b)))["effective_rank_5pct"] == 2
    assert spectrum(a)["condition_number"] is None
    zeros = np.zeros((2 * P + 1, 4, 3))
    assert np.isfinite(whitened_jacobian(zeros, [0, 1, 2], .5)["whitened"]).all()


def test_calibration_estimator_smoke(tmp_path):
    pytest.importorskip("jax")
    from abi.experiments.multi_policy.estimator import Estimator, fit
    phi = prior_markets(4, 23)
    condition = np.arange(12.0).reshape(4, 3)
    model = fit(phi, condition, steps=2, batch_size=4, width=8, depth=1)
    path=tmp_path/"test.msgpack"
    model.save(path)
    restored=Estimator.load(path)
    samples=restored.posterior(condition[:2], draws=4, steps=4, batch_cases=2)
    assert samples.shape == (2, 4, P)
    assert np.isfinite(samples).all()
    assert np.all(samples >= restored.low) and np.all(samples <= restored.high)


def test_paired_comparison_resamples_market_groups(tmp_path):
    from abi.experiments.multi_policy.report import paired_comparison
    from abi.simformer.data import RADIUS
    truth = prior_markets(6, 51)
    np.savez(tmp_path / "dataset.npz", test_phi=truth)
    panel_draws = np.repeat(truth[:, None, :], 4, axis=1)
    repeated_truth = np.repeat(truth, K, axis=0)
    single_draws = np.repeat(
        (repeated_truth + RADIUS / np.sqrt(3) * .2)[:, None, :], 4, axis=1
    )
    np.savez(tmp_path / "panel_0_posterior.npz", samples=panel_draws)
    for arm in ("pooled", "independent"):
        np.savez(tmp_path / f"{arm}_0_posterior.npz", samples=single_draws)
    np.savez(tmp_path / "repeat_0_posterior.npz", samples=panel_draws + RADIUS / np.sqrt(3) * .2)
    result = paired_comparison(tmp_path, bootstrap=32)
    for arm in result.values():
        for value in arm.values():
            assert value["gain_nrmse"] == pytest.approx(.2)
            assert value["ci95"] == pytest.approx([.2, .2])
