"""python -m abi.sales.demo --n 60 --weeks 52 [--optimize]"""

import argparse
import json

import numpy as np

from . import linear_baseline, simulate, synthetic_market
from .meanfield import simulate_meanfield
from .optimize import optimize


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--n", type=int, default=60)
    ap.add_argument("--weeks", type=int, default=52)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--optimize", action="store_true")
    args = ap.parse_args()
    pb = synthetic_market(args.n, args.weeks, args.seed)
    res = {
        name: {
            k: float(v) for k, v in r.items() if isinstance(v, (float, int, np.number))
        }
        for name, r in [
            ("abm", simulate(pb, seed=args.seed)),
            ("linear", linear_baseline(pb, seed=args.seed)),
            ("meanfield", simulate_meanfield(pb, seed=args.seed)),
        ]
    }
    if args.optimize:
        o = optimize(pb, seed=args.seed, iterations=10, population=8)
        res["optimized"] = {
            "theta": o["theta"].tolist(),
            "test": o["test"],
            "baseline": o["baseline"],
        }
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
