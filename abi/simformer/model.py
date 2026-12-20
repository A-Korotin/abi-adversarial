"""Amortized inference for a fixed sales scenario."""

from dataclasses import asdict
from pathlib import Path
import json

import jax
import numpy as np
import optax
from flax import serialization
from scipy.special import ndtr, ndtri

from abi.sales import BuyerPopulation, Market, PricingConfig, ProspectParams
from abi.sales.calibration import decode, encode
from .data import D, NAMES, PHI, THETA, X, RADIUS, THETA_LO, THETA_HI, observations
from .network import MaskSampler, Simformer, make_sampler, make_train


class Model:
    def __init__(self, market, params, mean, scale, width, depth):
        self.market = market
        self.params = params
        self.mean = mean
        self.scale = scale
        self.net = Simformer(D, d=width, depth=depth)
        self._sample = make_sampler(self.net, D)
        center = encode(market)
        self.low = np.r_[center - RADIUS, THETA_LO]
        self.high = np.r_[center + RADIUS, THETA_HI]

    def _normalize(self, rows):
        rows = np.asarray(rows, dtype=float)
        unit = (rows[..., :len(self.low)] - self.low) / (self.high - self.low)
        z = ndtri(np.clip(unit, 1e-6, 1 - 1e-6))
        kpis = (rows[..., X] - self.mean) / self.scale
        return np.concatenate((z, kpis), axis=-1).astype(np.float32)

    def sample(self, values, indices, n, *, steps=50, seed=0, guide=None, k=8.0):
        """Sample full rows given selected columns of one or n full rows.

        guide maps KPI names to soft (lower, upper) limits in sales units.
        """
        if n < 1 or steps < 1:
            raise ValueError("n and steps must be positive")
        values = np.asarray(values, dtype=float)
        if values.shape not in ((D,), (n, D)):
            raise ValueError(f"Expected one or {n} rows of length {D}")
        rows = np.broadcast_to(values, (n, D))
        mask = np.zeros(D, np.float32)
        mask[np.asarray(indices, dtype=int)] = 1
        known = mask.astype(bool)
        if not np.isfinite(rows[:, known]).all():
            raise ValueError("Conditions must be finite")
        fixed = known[:len(self.low)]
        parameters = rows[:, :len(self.low)][:, fixed]
        if np.any(parameters < self.low[fixed]) or np.any(parameters > self.high[fixed]):
            raise ValueError("Condition outside the training prior")
        bounds = []
        for name, (lo, hi) in (guide or {}).items():
            idx = NAMES.index(name)
            if idx not in X or known[idx] or not lo <= hi or not 0 < k < np.inf:
                raise ValueError("Expected ordered bounds on unknown KPIs and positive k")
            j = idx - X[0]
            bounds.append((
                idx,
                (lo - self.mean[j]) / self.scale[j],
                (hi - self.mean[j]) / self.scale[j],
            ))
        gi, gl, gh = np.asarray(bounds, np.float32).reshape(-1, 3).T
        z = np.asarray(
            self._sample(
                self.params, jax.random.PRNGKey(seed), self._normalize(rows), mask,
                n, steps, gi.astype(np.int32), gl, gh, np.float32(k),
            )
        )
        out = np.empty_like(rows)
        out[:, :len(self.low)] = self.low + ndtr(z[:, :len(self.low)]) * (self.high - self.low)
        out[:, X] = z[:, X] * self.scale + self.mean
        out[:, known] = rows[:, known]
        if not np.isfinite(out).all():
            raise FloatingPointError("Non-finite samples")
        return out

    def posterior(self, theta, result, n=256, **kwargs):
        """Draw encoded market vectors conditional on policy and sales."""
        if isinstance(result, dict) and len(result["sold_history"]) != self.market.T:
            raise ValueError("Sales history and training horizon differ")
        x = observations(result) if isinstance(result, dict) else np.asarray(result)
        row = np.zeros(D)
        if np.shape(theta) != THETA.shape or x.shape != X.shape:
            raise ValueError("Expected one policy and one observation vector")
        row[THETA], row[X] = theta, x
        return self.sample(row, np.r_[THETA, X], n, **kwargs)[:, PHI]

    def calibrate(self, theta, result, n=256, **kwargs) -> Market:
        """Decode the posterior mean in calibration coordinates."""
        return decode(self.market, self.posterior(theta, result, n, **kwargs).mean(0))

    def save(self, path):
        scenario = json.dumps(asdict(self.market), default=lambda a: a.tolist())
        state = dict(
            names=list(NAMES), scenario=scenario, params=jax.device_get(self.params),
            mean=self.mean, scale=self.scale, width=self.net.d, depth=self.net.depth,
        )
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(serialization.msgpack_serialize(state))

    @classmethod
    def load(cls, path):
        state = serialization.msgpack_restore(Path(path).read_bytes())
        if state.pop("names") != list(NAMES):
            raise ValueError("Incompatible sales coordinates")
        config = json.loads(state.pop("scenario"))
        config["population"]["weight_mean"] = tuple(config["population"]["weight_mean"])
        config["population"] = BuyerPopulation(**config["population"])
        config["prospect"] = ProspectParams(**config["prospect"])
        config["pricing"] = PricingConfig(**config["pricing"])
        return cls(Market(**config), **state)


def fit(
    market: Market, rows, *, steps=3000, batch_size=64,
    width=32, depth=2, seed=0, verbose=False,
) -> Model:
    """Fit on generate(market, ...) output. Keep evaluation rows separate."""
    rows = np.asarray(rows, dtype=float)
    if rows.ndim != 2 or rows.shape[1] != D or len(rows) < 2 or not np.isfinite(rows).all():
        raise ValueError(f"Expected at least two finite rows of length {D}")
    if min(steps, batch_size, width, depth) < 1 or width % 4:
        raise ValueError("Positive training settings and width divisible by four required")
    x = rows[:, X]
    scale = x.std(0)
    model = Model(market, None, x.mean(0), np.where(scale > 0, scale, 1), width, depth)
    parameters = rows[:, :len(model.low)]
    if np.any(parameters < model.low) or np.any(parameters > model.high):
        raise ValueError("Training rows outside the market prior")
    z = model._normalize(rows)
    key, init = jax.random.split(jax.random.PRNGKey(seed))
    dummy = np.zeros((1, D), np.float32)
    params = model.net.init(init, dummy, dummy, np.ones(1, np.float32))
    schedule = optax.cosine_decay_schedule(1e-3, steps, alpha=0.05)
    tx = optax.chain(optax.clip_by_global_norm(1), optax.adamw(schedule))
    opt = tx.init(params)
    step = make_train(model.net, tx)
    masks = MaskSampler(dict(phi=PHI, theta=THETA, x=X))
    rng = np.random.default_rng(seed)
    for i in range(steps):
        key, subkey = jax.random.split(key)
        batch = z[rng.integers(len(z), size=batch_size)]
        params, opt, loss = step(params, opt, batch, masks(rng, batch_size), subkey)
        if verbose and (i == 0 or (i + 1) % 500 == 0 or i + 1 == steps):
            print(f"step {i + 1} loss {float(loss):.5f}", flush=True)
    if not np.isfinite(float(loss)):
        raise FloatingPointError("Non-finite Simformer training loss")
    model.params = params
    return model
