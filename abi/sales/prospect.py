"""Reference-dependent utility; NumPy and JAX share these definitions."""
import numpy as np

DIRECTIONS = (-1., 1., 1.)


def value(d, alpha, loss_aversion, xp=np, smooth=0.0):
    if smooth > 0 and alpha != 1.0:
        # differentiable surrogate near zero; exact away in the small-epsilon limit
        g = (d*d + smooth*smooth)**(alpha/2) - smooth**alpha
        s = 0.5 * (1 + xp.tanh(d / smooth))
        return g * (s - loss_aversion * (1-s))
    magnitude = xp.abs(d)**alpha
    return xp.where(d >= 0, magnitude, -loss_aversion*magnitude)


def utility(features, refs, weights, loss_aversion, alpha, xp=np, smooth=0.0):
    d = xp.log(features / refs) * xp.asarray(DIRECTIONS)
    return xp.sum(weights * value(d, alpha, loss_aversion, xp, smooth), axis=-1)
