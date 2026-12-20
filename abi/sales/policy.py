"""Five-parameter hedonic dynamic pricing policy (price / market index)."""
import numpy as np

DIM = 5


def prices(theta, area, location, unsold_share, age, index, xp=np):
    # discount magnitude >=0; markup as inventory sells >=0.
    z = (theta[0] + theta[1]*xp.log(area/55.) + theta[2]*(location-.65)
         - xp.logaddexp(0., theta[3])*age/52.
         + xp.logaddexp(0., theta[4])*(1-unsold_share))
    return index * (.5 + 1./(1.+xp.exp(-xp.clip(z, -60., 60.))))


def initial_theta():
    return np.array([0., 0., 0., -5., -5.])
