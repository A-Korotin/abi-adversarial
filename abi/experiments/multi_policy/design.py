"""Fixed policy panel and observable-only simulation design."""
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass

import numpy as np

from abi.sales import simulate, synthetic_market
from abi.sales.calibration import decode, encode, NAMES as PHI_NAMES
from abi.simformer.data import observations, RADIUS, X_NAMES

POLICY_NAMES = ("neutral", "premium", "hedonic", "discount", "inventory")
POLICIES = np.array([
    [0.0, 0.0, 0.0, -5.0, -5.0],
    [1.2, 0.0, 0.0, -5.0, -5.0],
    [0.4, 1.0, -1.5, -5.0, -5.0],
    [0.8, 0.0, 0.0, -0.5, -5.0],
    [0.0, 0.0, 0.0, -5.0, 0.0],
])
POLICIES.setflags(write=False)
OLD_NAMES = ("sold_quarter", "sold_half", "sold_share", "revenue", "mean_price_m2", "mean_exposure")
K = len(POLICIES)
P = len(PHI_NAMES)


@dataclass(frozen=True)
class ExperimentConfig:
    train_markets: int = 2048
    test_markets: int = 256
    sensitivity_replicates: int = 512
    radius_fraction: float = 0.5
    workers: int = 6
    seed: int = 13013

    def __post_init__(self):
        if min(self.train_markets, self.test_markets, self.sensitivity_replicates) < 2:
            raise ValueError("At least two markets/replicates required")
        if not 0 < self.radius_fraction <= 1 or self.workers < 1:
            raise ValueError("Invalid sensitivity/worker configuration")


def _simulate_observations(job):
    phi, policy, seed, extended = job
    market = decode(synthetic_market(), phi)
    result = simulate(market, POLICIES[policy], int(seed))
    x = observations(result)
    if extended:
        return np.r_[x, result["mean_exposure"]]
    return x


def _run(jobs, workers):
    # Warm Numba before forking. No JAX computation is performed in workers.
    iterator = iter(jobs)
    first = next(iterator)
    first_result = _simulate_observations(first)
    if workers == 1:
        return np.array([first_result, *map(_simulate_observations, iterator)])
    with ProcessPoolExecutor(max_workers=workers) as pool:
        return np.array([first_result, *pool.map(_simulate_observations, iterator, chunksize=24)])


def prior_markets(n, seed):
    rng = np.random.default_rng(seed)
    return encode(synthetic_market()) + rng.uniform(-RADIUS, RADIUS, (n, P))


def panel(phi, seed, workers=1):
    """Same latent market under every known policy, independent trajectory seeds."""
    rng = np.random.default_rng(seed)
    seeds = rng.integers(0, 2**31, (len(phi), K))
    values = _run(((x, k, seeds[i, k], False)
                   for i, x in enumerate(phi) for k in range(K)), workers)
    return values.reshape(len(phi), K, len(X_NAMES))


def repeated_premium(phi, seed, workers=1):
    """Five independent trajectories under one preselected premium policy."""
    rng = np.random.default_rng(seed)
    seeds = rng.integers(0, 2**31, (len(phi), K))
    values = _run(((x, 1, seeds[i, k], False)
                   for i, x in enumerate(phi) for k in range(K)), workers)
    return values.reshape(len(phi), K, len(X_NAMES))


def single_dataset(n, seed, workers=1):
    """Independent latent draw for each one-policy simulation, balanced policies."""
    phi = prior_markets(n, seed)
    rng = np.random.default_rng(seed + 1)
    policy_ids = np.resize(np.arange(K), n)
    rng.shuffle(policy_ids)
    seeds = rng.integers(0, 2**31, n)
    obs = _run(((x, k, s, False) for x, k, s in zip(phi, policy_ids, seeds)), workers)
    return phi, policy_ids, obs


def flatten_panel(phi, obs):
    """Same simulation budget as panel; one policy observation per training row."""
    if obs.shape != (len(phi), K, len(X_NAMES)):
        raise ValueError("Unexpected panel shape")
    return np.repeat(phi, K, axis=0), np.tile(np.arange(K), len(phi)), obs.reshape(-1, len(X_NAMES))


def single_conditions(policy_ids, obs):
    return np.column_stack((POLICIES[np.asarray(policy_ids, int)], obs))


def panel_conditions(obs):
    if obs.ndim != 3 or obs.shape[1:] != (K, len(X_NAMES)):
        raise ValueError("Unexpected panel shape")
    return obs.reshape(len(obs), -1)


def sensitivity(config):
    """Central finite differences in units of a prior radius, common seeds.

    Returns [policy, base/low/high, replicate, new KPIs + exposure].
    """
    center = encode(synthetic_market())
    vectors = [center]
    for i in range(P):
        for side in (-1, 1):
            x = center.copy()
            x[i] += side * config.radius_fraction * RADIUS[i]
            vectors.append(x)
    seeds = np.random.default_rng(config.seed + 20).integers(0, 2**31,
                                                            config.sensitivity_replicates)
    shape = (K, len(vectors), len(seeds), len(X_NAMES) + 1)
    values = _run(((x, k, seed, True) for k in range(K) for x in vectors for seed in seeds),
                  config.workers)
    return values.reshape(shape)
