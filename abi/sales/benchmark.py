"""Small synthetic comparison of ABM vs approximate mean-field."""
import argparse,json
import numpy as np

from abi.sales import Market
from .config import synthetic_market
from .simulate import simulate
from .meanfield import simulate_meanfield


def compare(market: Market, seeds=range(16), representatives=8):
    seeds=list(seeds)
    if not seeds:
        raise ValueError("empty seeds")
    results={}
    for name,run in [("abm",lambda s: simulate(market,seed=s)),
                     ("linear",lambda s: simulate(market,seed=s,linear=True)),
                     ("meanfield",lambda s: simulate_meanfield(market,seed=s,representatives=representatives))]:
        metrics=[run(s) for s in seeds]
        results[name]={k:{"mean":float(np.mean([m[k] for m in metrics])),
                          "std":float(np.std([m[k] for m in metrics]))}
                       for k in ("sold_share","revenue","mean_exposure")}
    results["meanfield_minus_abm"]={k:results["meanfield"][k]["mean"]-results["abm"][k]["mean"]
                                   for k in ("sold_share","revenue","mean_exposure")}
    return results


def main():
    p=argparse.ArgumentParser()
    p.add_argument("--n",type=int,default=30)
    p.add_argument("--weeks",type=int,default=20)
    p.add_argument("--replicates",type=int,default=16)
    a=p.parse_args()
    print(json.dumps(compare(synthetic_market(a.n,a.weeks),range(a.replicates)),indent=2))


if __name__=="__main__":
    main()
