"""Expected-flow approximation of sales ABM.

Finite representative cohorts with expected Poisson mass. Soft affordability,
fractional consideration sets, simultaneous demand and capacity rationing.
Reference learning uses a weighted mean (not the ABM median). Rejected
demand returns to waiting. NumPy reference backend and optional JAX backend.
"""
import numpy as np

from . import Market
from .population import generate
from .policy import prices, initial_theta
from .prospect import utility


def _static(market, seed, representatives, xp):
    b = generate(market, seed, representatives)
    return {k: xp.asarray(v) for k,v in dict(
        arrival=b.arrival, budget=b.budget, refs=b.refs, weights=b.weights,
        lam=b.loss_aversion, patience=b.patience, mass=b.mass,
        rank=b.ranking, inv_rank=np.argsort(b.ranking, axis=1),
        area=market.area, loc=market.location, comp=market.competitors,
        sizes=market.competitor_sizes, index=market.index).items()}


def _run(market: Market, theta, st, xp, linear=False, scan=None, budget_softness=.015):
    p = market.population
    alpha = 1. if linear else market.prospect.alpha
    lam = xp.ones_like(st["lam"]) if linear else st["lam"]
    area, loc = st["area"], st["loc"]
    init = (xp.ones_like(area), xp.zeros_like(st["mass"]), st["refs"][:,0],
            xp.zeros_like(area), xp.zeros_like(area), xp.zeros_like(area))
    start = prices(theta, area, loc, 1., 0., st["index"][0], xp)
    def step(state,t):
        stock, active, refprice, revenue, sold_time, discount = state
        active = active + (st["arrival"] == t)*st["mass"]
        price = prices(theta,area,loc,xp.mean(stock),t,st["index"][t],xp)
        comp = st["comp"] * xp.stack([st["index"][t]/st["index"][0], xp.asarray(1.), xp.asarray(1.)])
        opts = xp.stack([price, area, loc], axis=1)
        refs = xp.stack([refprice,st["refs"][:,1],st["refs"][:,2]],axis=1)
        def aff(x):
            rel = (st["budget"][:,None]-x[None,:])/st["budget"][:,None]
            return .5*(1+xp.tanh(rel/(2*budget_softness)))
        av = aff(price*area)*stock[None,:]*(xp.abs(loc[None,:]-refs[:,2,None])<=p.segment_tolerance)
        ranked = xp.take_along_axis(av,st["rank"],axis=1)
        prev = xp.cumsum(ranked,axis=1)-ranked
        included = xp.minimum(ranked,xp.maximum(0.,p.consideration_size-prev))
        av = xp.take_along_axis(included,st["inv_rank"],axis=1)
        cv = aff(comp[:,0]*comp[:,1])*(xp.abs(comp[None,:,2]-refs[:,2,None])<=p.segment_tolerance)
        u = utility(opts[None,:,:],refs[:,None,:],st["weights"][:,None,:],lam[:,None,None],alpha,xp,smooth=1e-3)
        uc = utility(comp[None,:,:],refs[:,None,:],st["weights"][:,None,:],lam[:,None,None],alpha,xp,smooth=1e-3)
        wait = p.wait_utility-p.urgency*xp.maximum(0,t-st["arrival"])/st["patience"]
        vp = av*xp.exp(xp.clip(u,-50.,50.))
        vc = cv*st["sizes"]*xp.exp(xp.clip(uc,-50.,50.))
        vw = xp.exp(xp.clip(wait,-50.,50.))
        denom = xp.maximum(vp.sum(1)+vc.sum(1)+vw,1e-20)
        demand = active[:,None]*vp/denom[:,None]
        d = demand.sum(0)
        # Poisson acceptance approximation: bounded by vacancy and demand.
        sold = stock*(-xp.expm1(-d/xp.maximum(stock,1e-9)))
        share = sold/xp.maximum(d,1e-12)
        accepted = (demand*share[None,:]).sum(1)
        comp_sales = active*vc.sum(1)/denom
        waiting = xp.maximum(0.,active-accepted-comp_sales)
        active = waiting*(1-1/st["patience"])
        observed_weight = av.sum(1)+cv.sum(1)
        observed = (av@price+cv@comp[:,0])/xp.maximum(observed_weight,1e-12)
        refprice = refprice+p.reference_learning*(observed-refprice)*(observed_weight>1e-10)*(active>0)
        stock = xp.maximum(0.,stock-sold)
        revenue = revenue+sold*price*area
        sold_time = sold_time+sold*(t+1)
        discount = discount+sold*(1-price/start)
        return (stock,active,refprice,revenue,sold_time,discount), 1-xp.mean(stock)
    if scan is None:
        state = init
        history = []
        for t in range(market.T):
            state,h = step(state,t)
            history.append(h)
        history = xp.stack(history)
    else:
        state,history = scan(step,init,xp.arange(market.T))
    stock,active,_,rev,exposure,discount = state
    sold = 1-stock
    return dict(sold_share=xp.mean(sold), revenue=xp.sum(rev),
                mean_price_m2=xp.sum(rev)/xp.maximum(xp.sum(sold*area),1e-9),
                mean_exposure=xp.mean(exposure+stock*market.T),
                mean_discount=xp.sum(discount)/xp.maximum(xp.sum(sold),1e-9),
                sold_history=history, active_buyers=xp.sum(active))


def simulate_meanfield(market,theta=None,seed=0,representatives=8,linear=False,backend="numpy"):
    theta = initial_theta() if theta is None else theta
    if backend == "numpy":
        return _run(market,np.asarray(theta),_static(market,seed,representatives,np),np,linear)
    if backend == "jax":
        import jax
        import jax.numpy as jnp
        return _run(market,jnp.asarray(theta),_static(market,seed,representatives,jnp),jnp,linear,jax.lax.scan)
    raise ValueError("backend must be numpy or jax")


def optimize_gradient(market,seed=0,representatives=8,steps=100,lr=.05,target=.9,penalty=10.):
    """Optional JAX Adam; expected sold-share penalty, not a chance guarantee."""
    import jax
    import jax.numpy as jnp
    st = _static(market,seed,representatives,jnp)
    scale = float(market.index[0]*market.area.sum())
    def loss(th):
        r = _run(market,th,st,jnp,False,jax.lax.scan)
        return -r["revenue"]/scale+penalty*jax.nn.softplus((target-r["sold_share"])/.01)*.01
    vg = jax.jit(jax.value_and_grad(loss))
    th = jnp.asarray(initial_theta())
    m = jnp.zeros_like(th); v = jnp.zeros_like(th)
    for t in range(1,steps+1):
        _,g = vg(th)
        m=.9*m+.1*g; v=.999*v+.001*g*g
        th=th-lr*(m/(1-.9**t))/(jnp.sqrt(v/(1-.999**t))+1e-8)
    return np.asarray(th)
