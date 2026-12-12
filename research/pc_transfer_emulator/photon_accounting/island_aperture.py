"""Periodic spatial illumination and a bounded residual to the geometry CNN.

All features of a proposal are evaluated on a single dose. The face sums and
maxima preserve cubic symmetry. No angular transfer, teacher or seed at inference.
"""

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import logit

from . import island_latent_trajectory as decoder

SCHEMA = "periodic-face-residual-v1"


def _positive(a):
    return np.log1p(5 * np.maximum(a, 0))


def _smooth(a, scale):
    return gaussian_filter(a, scale, mode="wrap")


def _ring(a, axis):
    return (
        sum(
            np.roll(a, step, other)
            for other in range(3)
            if other != axis
            for step in (1, -1)
        )
        / 4
    )


def _faces(p, density, donors, neutral, clear, thin, contrast, depleted):
    """Stream the six faces, keeping only running means and selected extrema."""
    opening = np.maximum(1 - density / (p + _smooth(donors, 0.7) + 0.0001), 0) * clear
    mean = {}
    peak = {}
    for axis in range(3):
        edge = _ring(donors, axis)
        outer = _ring(p * clear, axis)
        diagonal = _ring(clear, axis)
        far = 0.6 * outer + 0.4 * p * clear
        for sign in (1, -1):

            def shift(a, k=1, sign=sign, axis=axis):
                return np.roll(a, k * sign, axis)

            transmission = shift(clear)
            opacity = shift(thin)
            excess = shift(donors)
            spent = shift(depleted)
            weight = shift(density)
            offset = shift(edge)
            column = transmission * shift(clear, 2)
            second = shift(donors, 2)
            opposite = shift(neutral, -1)
            exposure = 0.35 * shift(outer) + 0.16 * shift(p, 2) + 0.22 * shift(far, 2)
            incident = transmission * exposure
            values = (
                shift(neutral),
                transmission,
                opacity,
                excess,
                excess**2,
                spent,
                spent / (weight + 0.05),
                shift(p),
                weight,
                shift(contrast),
                transmission * offset,
                transmission * second,
                column,
                column * shift(far, 3),
                column * shift(p, 3),
                column * shift(clear, 3) * shift(far, 4),
                opacity * shift(p, 2),
                opacity * offset,
                shift(diagonal) * transmission,
                shift(diagonal) * excess,
                weight * transmission,
                transmission * opposite,
                excess * opposite,
                excess * transmission,
                excess / 6 + transmission * (0.5 * offset + 0.25 * second) / 6,
                incident,
                shift(opening) * exposure,
                shift(opening),
                incident * opposite,
                transmission * spent,
                transmission * spent * shift(clear, -1),
            )
            for i, value in enumerate(values):
                mean[i] = mean.get(i, 0) + value
                if i in (0, 3, 5, 6, 10, 11, 15, 24, 25, 26, 27):
                    peak[i] = np.maximum(peak.get(i, 0), value)
    for i, total in mean.items():
        avg = total / 6
        yield avg if i in (0, 1, 2, 5, 6, 8, 9, 12, 18, 27) else _positive(avg)
        if i in peak:
            yield _positive(peak[i])


def features(s, c, z, upper, before, after, x):
    """Turn native fields and two mass-projected predictions into local features."""
    density = c / c.mean()
    p = s / c.mean()
    ratio = p / density
    neutral = x * density
    depleted = density * (upper - x)
    donors = (p - density).clip(min=0)
    clear = np.exp(-35 * neutral)
    thin = np.exp(-6 * neutral)
    contrast = (before - after) * density
    result = np.empty((c.size, 82), np.float32)

    def columns():
        yield from (
            x,
            upper,
            before - after,
            np.abs(before - after),
            np.log(density),
            _positive(p),
            _positive(ratio),
            np.sqrt(ratio / (0.1 + ratio)),
            upper - x,
            _positive(depleted),
            _positive(donors),
            _positive(neutral),
            clear,
            thin,
            p.mean(),
            np.log((1 + z) / 7.5),
            np.log1p(len(x) / 8),
        )
        for scale in (0.75, 1.6, 3.2):
            d, a, b, n, u, t, h, w = (
                _smooth(v, scale)
                for v in (
                    density,
                    p,
                    donors,
                    neutral,
                    density * upper,
                    clear,
                    contrast,
                    depleted,
                )
            )
            yield from (
                _positive(a / d),
                _positive(b),
                _positive(b / (u + 0.05)),
                _positive(n),
                t,
                h,
                w,
            )
        rho = _smooth(density, 0.8)
        for scale in (0.65, 1.35):
            yield _positive(_smooth(donors, scale) / rho)
        yield from _faces(p, density, donors, neutral, clear, thin, contrast, depleted)

    for i, v in zip(range(result.shape[1]), columns(), strict=True):
        result[:, i] = np.ravel(v)
    return result


def _logits(x, upper):
    fraction = np.divide(x, upper, out=np.zeros_like(x), where=upper > 0)
    return logit(np.clip(fraction, 1e-7, 1 - 1e-7))


def _normalize(features, mean, scale):
    return np.clip((features - mean) / scale, -5, 5)


def _forward(x, w, training=False):
    a = np.tanh(x @ w[0] + w[1])
    h = np.tanh(a @ w[2] + w[3])
    z = (h @ w[4] + w[5])[:, 0]
    return (z, (x, a, h)) if training else z


def _update(head, f, x, upper, c, mass):
    """Retain the threshold information of the front while correcting partial gas."""
    if head.get("schema") != SCHEMA:
        raise ValueError("Unknown aperture checkpoint")
    weights = [np.asarray(a, np.float32) for a in head["weights"]]
    mean, scale = (np.asarray(head[k], np.float32) for k in ("mean", "scale"))
    correction = np.empty(c.size, np.float32)
    for start in range(0, c.size, 32768):
        batch = slice(start, start + 32768)
        correction[batch] = _forward(_normalize(f[batch], mean, scale), weights)
    logits = _logits(x, upper) + head["gain"] * correction.reshape(c.shape)
    return decoder._capped_odds(logits, upper, c, mass)


def correct(head, f, x, upper, c, mass):
    """Blend at fixed mass across a continuous transition between training objectives."""
    mix = float(np.clip((mass - 0.16) / 0.12, 0, 1)) if "early" in head else 0.0
    if mix:
        early = _update(head["early"], f, x, upper, c, mass)
        if mix == 1:
            return early
    trial = _update(head, f, x, upper, c, mass)
    taper = -np.expm1(-(((x - 0.9) / 0.06) ** 2))
    late = decoder._project(x + taper * (trial - x), upper, c, mass)
    return (1 - mix) * late + mix * early if mix else late


def apply(head, s, c, raw, upper, mass, before, after, *, redshift):
    """Apply one residual field in the allowed local and global budget."""
    if not 0.0004 < mass < 0.999:
        return raw
    f = features(s, c, redshift, upper, before, after, raw)
    return correct(head, f, raw, upper, c, mass)
