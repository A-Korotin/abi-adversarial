"""Calibration-only conditional Simformer using the project's score network.

The same architecture, fixed conditioning mask, optimizer and update count
are used in the one-policy and panel arms. We do not change production Model.
"""
from pathlib import Path
import time

import jax
import numpy as np
import optax
from flax import serialization
from scipy.special import ndtr, ndtri

from abi.sales import synthetic_market
from abi.sales.calibration import encode
from abi.simformer.data import RADIUS
from abi.simformer.network import Simformer, make_sampler, make_train
from .design import P


class Estimator:
    def __init__(self, mean, scale, width=32, depth=2):
        self.mean = np.asarray(mean)
        self.scale = np.asarray(scale)
        self.low = encode(synthetic_market()) - RADIUS
        self.high = encode(synthetic_market()) + RADIUS
        self.net = Simformer(P + len(mean), d=width, depth=depth)
        self.mask = np.r_[np.zeros(P, np.float32), np.ones(len(mean), np.float32)]
        self.params = None
        self.sampler = make_sampler(self.net, len(self.mask))

    def normalize(self, phi, condition):
        if phi.shape != (len(condition), P) or condition.ndim != 2 or condition.shape[1] != len(self.mean):
            raise ValueError("Unexpected parameter or conditioning shape")
        z = ndtri(np.clip((phi - self.low) / (self.high - self.low), 1e-6, 1 - 1e-6))
        return np.column_stack((z, (condition - self.mean) / self.scale)).astype(np.float32)

    def posterior(self, condition, draws=64, steps=50, batch_cases=8):
        if draws < 2 or steps < 1 or batch_cases < 1:
            raise ValueError("Invalid evaluation configuration")
        samples = []
        for i in range(0, len(condition), batch_cases):
            c = np.repeat(condition[i:i + batch_cases], draws, axis=0)
            rows = self.normalize(np.broadcast_to((self.low + self.high) / 2, (len(c), P)), c)
            z = np.asarray(self.sampler(
                self.params, jax.random.PRNGKey(i + 1103), rows, self.mask,
                len(c), steps, np.array([], np.int32), np.array([], np.float32),
                np.array([], np.float32), np.float32(0.0),
            ))
            samples.append(self.low + ndtr(z[:, :P]) * (self.high - self.low))
        return np.concatenate(samples).reshape(len(condition), draws, P)

    def save(self, path):
        Path(path).write_bytes(serialization.msgpack_serialize({
            "mean": self.mean, "scale": self.scale, "width": self.net.d,
            "depth": self.net.depth, "params": jax.device_get(self.params),
        }))

    @classmethod
    def load(cls, path):
        state = serialization.msgpack_restore(Path(path).read_bytes())
        model = cls(state["mean"], state["scale"], state["width"], state["depth"])
        model.params = state["params"]
        return model


def fit(phi, condition, steps=6000, batch_size=64, seed=0, width=32, depth=2):
    if min(steps, batch_size, depth, width) < 1 or width % 4:
        raise ValueError("Invalid training configuration")
    if len(phi) < 2 or not np.isfinite(phi).all() or not np.isfinite(condition).all():
        raise ValueError("Invalid training data")
    scale = condition.std(0)
    model = Estimator(condition.mean(0), np.where(scale > 0, scale, 1), width, depth)
    z = model.normalize(phi, condition)
    key, init = jax.random.split(jax.random.PRNGKey(seed))
    dummy = np.zeros((1, z.shape[1]), np.float32)
    params = model.net.init(init, dummy, dummy, np.ones(1, np.float32))
    tx = optax.chain(optax.clip_by_global_norm(1), optax.adamw(
        optax.cosine_decay_schedule(1e-3, steps, alpha=0.05)))
    state = tx.init(params)
    train = make_train(model.net, tx)
    mask = np.broadcast_to(model.mask, (batch_size, z.shape[1]))
    rng = np.random.default_rng(seed)
    start = time.perf_counter()
    for i in range(steps):
        key, subkey = jax.random.split(key)
        rows = z[rng.integers(len(z), size=batch_size)]
        params, state, loss = train(params, state, rows, mask, subkey)
        if i == 0 or (i + 1) % 500 == 0 or i + 1 == steps:
            print(f"step {i+1}/{steps}, loss {float(loss):.5f}, {time.perf_counter()-start:.1f}s", flush=True)
    if not np.isfinite(float(loss)):
        raise FloatingPointError("Non-finite training loss")
    model.params = params
    return model
