"""Matched linear-utility control, same arrivals and decision noise."""
from .simulate import simulate


def linear_baseline(market, theta=None, seed=0):
    return simulate(market, theta, seed, linear=True)
