"""Reproduce the synthetic training and held-out evaluation."""

import argparse
import json
from pathlib import Path

import numpy as np

from abi.sales import synthetic_market
from abi.sales.calibration import encode
from .data import PHI, PHI_NAMES, RADIUS, THETA, X, generate
from .model import Model, fit


def evaluate(model, test, draws=64):
    """Compare posterior means with a constant prior-mean estimator."""
    samples = []
    for i in range(0, len(test), 8):
        rows = np.repeat(test[i:i+8], draws, axis=0)
        samples.append(model.sample(rows, np.r_[THETA, X], len(rows), seed=i)[:, PHI])
    posterior = np.concatenate(samples).reshape(len(test), draws, len(PHI))
    truth = test[:, PHI]
    lo, hi = np.quantile(posterior, [0.05, 0.95], axis=1)
    coverage = ((lo <= truth) & (truth <= hi)).mean(0)

    def error(estimate):
        return np.sqrt(np.mean(((estimate-truth) / (RADIUS / np.sqrt(3)))**2, axis=0))

    prior = error(encode(model.market))
    post = error(posterior.mean(1))
    return {
        name: dict(prior_nrmse=prior[j], posterior_nrmse=post[j], coverage90=coverage[j])
        for j, name in enumerate(PHI_NAMES)
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--train", type=int, default=4096)
    parser.add_argument("--test", type=int, default=256)
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--output", type=Path, default=Path("resources/synthetic.msgpack"))
    args = parser.parse_args()
    if args.train < 2 or args.test < 1 or args.steps < 1:
        parser.error("Need at least two training examples, one test example and one step")
    market = synthetic_market()
    rows = generate(market, args.train + args.test, seed=42)
    model = fit(market, rows[:args.train], steps=args.steps, verbose=True)
    model.save(args.output)
    metrics = evaluate(Model.load(args.output), rows[args.train:])
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
