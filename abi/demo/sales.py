from abi.sales import synthetic_market, simulate, linear_baseline
from abi.sales.optimize import optimize
from abi.sales.meanfield import simulate_meanfield

if __name__=="__main__":
    SEED = 42
    market = synthetic_market(30, 52, seed=SEED)
    r = simulate(market, seed=SEED)
    control = linear_baseline(market, seed=SEED)
    mf = simulate_meanfield(market, seed=SEED)
    opt = optimize(market, iterations=20, population=8)
    print(opt["test"], opt["baseline"])