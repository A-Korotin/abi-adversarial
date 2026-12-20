from abi.sales import synthetic_market, simulate, linear_baseline
from abi.sales.optimize import optimize
from abi.sales.meanfield import simulate_meanfield

market = synthetic_market(30, 20, seed=0)
r = simulate(market, seed=0)
control = linear_baseline(market, seed=0)
mf = simulate_meanfield(market, seed=0)
opt = optimize(market, iterations=10, population=8)
print(opt["test"], opt["baseline"])