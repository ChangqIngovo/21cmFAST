"""Calibrate the first-shell amplitude at intermediate neutral fractions.

The shell contains only the 18 fundamental/diagonal modes with |n| < 1.5.
A bounded perturbation redistributes neutral atoms at fixed total neutral mass.
Only the scalar stage-dependent gain is learned from independent training seeds.
"""

from functools import lru_cache

import numpy as np
from scipy.optimize import least_squares


KNOTS = (0.30, 0.45, 0.60, 0.75, 0.90, 0.97)
GAIN_LIMIT = 0.35


@lru_cache(maxsize=4)
def modes(n):
    axis = np.fft.fftfreq(n) * n
    radius2 = axis[:, None, None]**2 + axis[None, :, None]**2 + axis[None, None, :]**2
    return np.where((radius2 > 0) & (radius2 < 2.25))


def direction(xhi, density, upper):
    room = np.maximum(0., np.minimum(1., upper) - xhi)
    mobility = np.minimum(xhi, room)
    weights = density * mobility
    movable = weights.sum(dtype=np.float64)
    if movable == 0.:
        return np.zeros_like(xhi)
    index = modes(len(xhi))
    field = np.fft.fftn(density*xhi)
    selected = np.zeros_like(field)
    selected[index] = field[index]
    spatial = np.fft.ifftn(selected).real
    spatial -= np.sum(weights * spatial) / movable
    peak = np.max(np.abs(spatial))
    return mobility * (spatial / peak) if peak else np.zeros_like(xhi)


def training_row(q, base, density, upper, target):
    if not KNOTS[0] < q < KNOTS[-1]:
        return None
    select = modes(len(base))
    ft = np.fft.fftn(density * target)[select]
    p = np.mean(abs(ft)**2)
    if p <= np.finfo(float).tiny:
        return None
    fb = np.fft.fftn(density * base)[select]
    fd = np.fft.fftn(density * direction(base, density, upper))[select]
    return (q, np.mean(abs(fd)**2)/p, 2*np.mean((fb*fd.conj()).real)/p,
            np.mean(abs(fb)**2)/p - 1.)


def fit(rows):
    if not rows:
        return [0.] * len(KNOTS)
    q, a, b, c = np.asarray(rows).T
    def residual(inner):
        gains = np.r_[0., inner, 0.]
        g = np.interp(q, KNOTS, gains)
        # Equal weight per sample; ridge regularizes weakly constrained knots.
        return np.r_[a*g*g + b*g + c, 0.015 * np.diff(gains, 2)]
    result = least_squares(residual, np.zeros(len(KNOTS)-2), bounds=(-GAIN_LIMIT, GAIN_LIMIT))
    return np.r_[0., result.x, 0.].tolist()
