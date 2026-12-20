"""Small synthetic comparison of ABM vs approximate mean-field."""

import argparse
import json

import numpy as np

from .config import Market, synthetic_market
from .meanfield import DEFAULT_REPRESENTATIVES, simulate_meanfield
from .simulate import simulate

METRICS = ("sold_share", "revenue", "mean_exposure")


def compare(
    market: Market, seeds=range(16), representatives: int = DEFAULT_REPRESENTATIVES
) -> dict:
    """Compare three simulations over identical seeds."""
    seeds = list(seeds)
    if not seeds:
        raise ValueError("empty seeds")
    results = {}
    for name, run in [
        ("abm", lambda s: simulate(market, seed=s)),
        ("linear", lambda s: simulate(market, seed=s, linear=True)),
        (
            "meanfield",
            lambda s: simulate_meanfield(
                market, seed=s, representatives=representatives
            ),
        ),
    ]:
        metrics = [run(s) for s in seeds]
        results[name] = {
            k: {
                "mean": float(np.mean([m[k] for m in metrics])),
                "std": float(np.std([m[k] for m in metrics])),
            }
            for k in METRICS
        }
    results["meanfield_minus_abm"] = {
        k: results["meanfield"][k]["mean"] - results["abm"][k]["mean"] for k in METRICS
    }
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--weeks", type=int, default=20)
    p.add_argument("--replicates", type=int, default=16)
    a = p.parse_args()
    print(
        json.dumps(
            compare(synthetic_market(a.n, a.weeks), range(a.replicates)), indent=2
        )
    )


if __name__ == "__main__":
    main()
