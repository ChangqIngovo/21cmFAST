"""Constrain the atom-weighted inventory by shifting neutral log-odds within cell bounds."""
import numpy as np
from scipy.special import expit, logit


def project(raw, capacity, target, upper, *, return_vjp=False):
    """Match a scalar neutral mass fraction. The optional pullback holds this budget fixed."""
    r, c, u = (np.asarray(x, dtype=np.float64) for x in (raw, capacity, upper))
    if r.shape != c.shape or u.shape != c.shape or not c.size:
        raise ValueError("Mismatched projection fields")
    if (not all(np.isfinite(x).all() for x in (r, c, u)) or c.min() <= 0. or
            u.min() < 0. or u.max() > 1. or not np.isfinite(target) or not 0. <= target <= 1.):
        raise ValueError("Nonphysical projection inputs")
    weights = c / np.sum(c, dtype=np.float64)
    qmax = float(np.sum(weights * u))
    eps = np.finfo(float).eps
    if target > qmax + 16.*eps:
        raise ValueError("Neutral budget exceeds the local absorption bounds")
    def constant(y):
        if return_vjp:
            return y, lambda g: np.zeros_like(y)
        return y
    if target == 0. or qmax == 0.:
        return constant(np.zeros_like(r))
    if target >= qmax:
        return constant(u.copy())

    # Keep exactly exhausted cells and cells at their upper bound whenever
    # the requested inventory can be allocated on the remaining support.
    y = np.clip(r, 0., u)
    fixed_high = (u > 0.) & (y == u)
    active = (y > 0.) & (y < u)
    locked = float(np.sum(weights[fixed_high] * u[fixed_high]))
    room = float(np.sum(weights[active] * u[active]))
    if locked < target < locked + room:
        y[active] = 0.
    else:
        y.fill(0.)
        active = u > 0.
        locked, room = 0., qmax
    w, hi = weights[active], u[active]
    fraction = np.asarray(r[active] / hi)
    base = np.clip(fraction, 1.e-14, 1.-1.e-14)
    logits = logit(base)
    measure = w * hi
    wanted = float(target - locked)
    ratio = np.clip(wanted / room, np.nextafter(0., 1.), np.nextafter(1., 0.))
    center = logit(ratio)
    lo, high = center - logits.max(), center - logits.min()
    shift = np.clip(0., lo, high)
    for _ in range(65):
        p = expit(logits + shift)
        error = float(np.sum(measure * p)) - wanted
        if abs(error) <= 4.*eps*max(min(wanted, room-wanted), eps*room):
            break
        if error > 0.:
            high = shift
        else:
            lo = shift
        slope = float(np.sum(measure * (p*(1.-p))))
        new = shift - error/slope if slope > 0. else np.inf
        new = new if lo < new < high else (lo + high) * .5
        if new == shift:
            break
        shift = new
    p = expit(logits + shift)
    y[active] = hi*p
    if not return_vjp:
        return y
    response = hi * (p*(1.-p))
    total_response = float(np.sum(w * response))
    diagonal = p*(1.-p) / (base*(1.-base))
    diagonal[fraction != base] = 0.
    def pullback(upstream):
        g = np.asarray(upstream, dtype=np.float64)
        if g.shape != y.shape:
            raise ValueError("Projection gradient has the wrong shape")
        out = np.zeros_like(r)
        if total_response > 0.:
            ga = g[active]
            out[active] = diagonal * (ga - w * (np.sum(ga * response) / total_response))
        return out
    return y, pullback
