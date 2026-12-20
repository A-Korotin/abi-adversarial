"""One market step: hard budget constraints and exclusive irreversible sales."""
import numpy as np

from . import Market
from .population import Buyers
from .prospect import utility


def step(market: Market, buyers: Buyers, t, price, refs, active, sold_at, sale_price, seed, linear=False):
    p = market.population
    alpha = 1. if linear else market.prospect.alpha
    # Per-week independent streams with fixed buyer-index keys: price policies
    # cannot change random draws of buyers who remain in both trajectories.
    rng = np.random.default_rng([seed, t, 172])
    m = len(active)
    order_key = rng.random(m)
    choice_u = rng.random(m)
    exit_u = rng.random(m)
    active |= buyers.arrival == t
    portfolio = np.column_stack([price, market.area, market.location])
    comp = market.competitors.copy()
    comp[:,0] *= market.index[t]/market.index[0]
    idx = np.flatnonzero(active)
    purchases = exits = competitor_sales = 0
    for i in idx[np.argsort(order_key[idx])]:
        ranking = buyers.ranking[i]
        eligible = ((sold_at[ranking] < 0) &
            (price[ranking]*market.area[ranking] <= buyers.budget[i]) &
            (np.abs(market.location[ranking]-refs[i,2]) <= p.segment_tolerance))
        j = ranking[eligible][:p.consideration_size]
        c = np.flatnonzero((comp[:,0]*comp[:,1] <= buyers.budget[i]) &
            (np.abs(comp[:,2]-refs[i,2]) <= p.segment_tolerance))
        lam = 1. if linear else buyers.loss_aversion[i]
        u = utility(portfolio[j], refs[i], buyers.weights[i], lam, alpha)
        uc = utility(comp[c], refs[i], buyers.weights[i], lam, alpha)+np.log(market.competitor_sizes[c])
        wait = p.wait_utility - p.urgency*(t-buyers.arrival[i])/buyers.patience[i]
        v = np.r_[u, uc, wait]
        prob = np.exp(v-v.max())
        k = min(np.searchsorted(np.cumsum(prob), choice_u[i]*prob.sum(), side="right"), len(prob)-1)
        if k < len(j):
            sold_at[j[k]] = t
            sale_price[j[k]] = price[j[k]]
            active[i] = False
            purchases += 1
        elif k < len(j)+len(c):
            active[i] = False
            competitor_sales += 1
        elif exit_u[i] < 1/buyers.patience[i]:
            active[i] = False
            exits += 1
        else:
            observed = np.r_[price[j], comp[c,0]]
            if len(observed):
                refs[i,0] += p.reference_learning*(np.median(observed)-refs[i,0])
    return purchases, competitor_sales, exits
