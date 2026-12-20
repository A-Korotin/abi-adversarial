"""Derivative-free price-policy search on the actual stochastic simulator."""
import numpy as np
from scipy.stats import rankdata

from .policy import initial_theta
from .simulate import simulate


def evaluate(market, theta, seeds, target=.9, linear=False):
    results = [simulate(market, theta, int(s), linear) for s in seeds]
    if not results:
        raise ValueError("at least one seed required")
    sold = np.array([r["sold_share"] for r in results])
    rev = np.array([r["revenue"] for r in results])
    return dict(sold_share=float(sold.mean()), revenue=float(rev.mean()),
                feasible_frac=float(np.mean(sold >= target)),
                mean_shortfall=float(np.maximum(0, target - sold).mean()),
                mean_exposure=float(np.mean([r["mean_exposure"] for r in results])))


def optimize(market, iterations=25, population=12, seed=0, target=.9, penalty=10.,
             train_replicates=3, test_replicates=16, sigma=.3, lr=.08):
    """Mirrored ES + rank transformation + Adam; held-out stochastic validation."""
    if population < 2 or population % 2 or min(iterations, train_replicates, test_replicates) < 1:
        raise ValueError("positive iterations/replicates and even population >=2 required")
    rng = np.random.default_rng(seed)
    train_rng = np.random.default_rng([seed, 1])
    test_rng = np.random.default_rng([seed, 2])
    th = initial_theta()
    m = np.zeros_like(th);
    v = m.copy()
    scale = market.index[0] * market.area.sum()
    history = []
    for t in range(1, iterations + 1):
        eps = rng.standard_normal((population // 2, len(th)))
        eps = np.concatenate([eps, -eps])
        seeds = train_rng.integers(0, 2 ** 31 - 1, train_replicates)
        vals = [evaluate(market, th + sigma * e, seeds, target) for e in eps]
        losses = np.array([-r["revenue"] / scale + penalty * r["mean_shortfall"] for r in vals])
        # Average rank for ties; no spurious direction for identical scores.

        ranks = (rankdata(losses) - 1) / (population - 1) - .5
        g = (ranks[:, None] * eps).mean(0) / sigma
        m = .9 * m + .1 * g;
        v = .999 * v + .001 * g * g
        th -= lr * (m / (1 - .9 ** t)) / (np.sqrt(v / (1 - .999 ** t)) + 1e-8)
        history.append(float(losses.mean()))
    seeds = test_rng.integers(0, 2 ** 31 - 1, test_replicates)
    return dict(theta=th, history=history, test=evaluate(market, th, seeds, target),
                baseline=evaluate(market, initial_theta(), seeds, target))
