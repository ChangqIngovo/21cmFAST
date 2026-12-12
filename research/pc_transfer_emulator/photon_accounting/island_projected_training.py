"""Fine-tune a periodic CNN through its bounded, mass-conserving output layer."""

from functools import lru_cache

import numpy as np

from research.pc_field_emulator.evaluation import _shell_geometry

from . import island_distilled_field as cnn
from .island_front_model import _capped_odds


@lru_cache(maxsize=8)
def _shells(n):
    mask, bins, mult, occupied, _ = _shell_geometry(n, float(n))
    return mask, bins, mult, occupied


def _spectrum(x, truth, rho):
    """Return robust symmetric shell loss and its analytic grid derivative."""
    mask, bins, mult, keys = _shells(len(x))
    pred = np.fft.rfftn(x * rho)
    target = np.fft.rfftn(truth * rho)
    a, b = (
        np.bincount(bins, weights=mult * np.abs(f[mask]) ** 2) for f in (pred, target)
    )
    # Regularize only the training loss. Scoring uses the uncensored spectra.
    floor = 1.0e-12 * x.size**2
    denom = a + b + floor
    ratio = 2 * (a - b) / denom
    d = np.sqrt(ratio**2 + 0.03**2)
    factor = np.where(keys + 0.5 <= len(x) / 4, 2.0, 1.0)
    factor /= factor.sum()
    grad = np.zeros_like(a)
    grad[keys] = factor * (ratio / d * 2 * (2 * b + floor) / denom**2)[keys]
    pred[~mask] = 0
    pred[mask] *= grad[bins]
    return float(factor @ d[keys]), 2 * x.size * rho * np.fft.irfftn(
        pred, s=x.shape, axes=(0, 1, 2)
    )


def _objective(logits, upper, truth, rho, spectral_weight):
    m = np.average(truth, weights=rho)
    x = _capped_odds(logits, upper, rho, m)
    frac = np.divide(x, upper, out=np.zeros_like(x), where=upper > 0)
    err = x - truth
    smooth = np.sqrt(err**2 + 0.009**2)
    importance = 1.0 + 1.5 * np.exp(-0.5 * ((truth - 0.9) / 0.07) ** 2)
    importance /= max(1.0, np.sum(importance * (upper > 0.001)))
    ce = -truth * np.log(np.maximum(frac, 1.0e-30)) - np.maximum(
        0, upper - truth
    ) * np.log(np.maximum(1 - frac, 1.0e-30))
    loss = np.sum(importance * (smooth + 0.15 * ce))
    dx = importance * err / smooth
    if spectral_weight and m > 0.003:
        spec, ds = _spectrum(x, truth, rho)
        loss += spectral_weight * spec
        dx += spectral_weight * ds
    velocity = x * (1.0 - frac)
    grad = velocity * dx + 0.15 * importance * err
    # The shared logit shift is implicit. Its VJP removes any normal component.
    normal = rho * velocity
    if normal.sum() > 1.0e-16:
        grad -= normal * (grad.sum() / normal.sum())
    else:
        grad.fill(0)
    return float(loss), grad


def examples(rows):
    """Form full periodic training volumes, including the target mass only in the loss."""
    for row in rows:
        c, s, z, box = (row[k] for k in ("c", "s", "redshift", "box_len"))
        s, c = cnn._inputs(s, c, z, box, row["periods"])
        for k, y in zip(row["stages"], row["xhi_stages"], strict=True):
            if (
                not 0 <= k <= 32
                or y.shape != c.shape
                or not np.isfinite(y).all()
                or np.any((y < 0) | (y > 1))
            ):
                raise ValueError("Invalid training exposure or xHI field")
            if k and np.average(y, weights=c) > 0.0005:
                x, u = cnn._native(s * (k / 32), c, z, box, row["periods"])
                yield x, u, y, c / c.mean()


def refine(
    model,
    data,
    *,
    training_seeds,
    steps=12000,
    spectral_weight=0.035,
    rate=0.0006,
    seed=91831,
):
    """Optimize fixed-mass spatial allocation on complete periodic boxes."""
    if model.get("schema") != cnn.SCHEMA or not set(model["training_seeds"]) <= set(
        training_seeds
    ):
        raise ValueError("Expected a CNN fitted only on the training split")
    if (
        not data
        or type(steps) is not int
        or steps < 1
        or not np.isfinite([rate, spectral_weight]).all()
        or rate <= 0
        or spectral_weight < 0
    ):
        raise ValueError("Invalid projected training data or schedule")
    weights = [np.array(w, dtype=np.float32) for w in model["weights"]]
    mean = [np.zeros_like(w) for w in weights]
    var = [np.zeros_like(w) for w in weights]
    rng = np.random.default_rng(seed)
    for t in range(1, steps + 1):
        if (t - 1) % len(data) == 0:
            order = rng.permutation(len(data))
        x, u, y, rho = data[order[(t - 1) % len(data)]]
        logits, cache = cnn._forward(x, weights, training=True)
        _, g = _objective(logits.astype(float), u, y, rho, spectral_weight)
        gradients = cnn._backward(x, weights, cache, g.astype("f"))
        lr = rate * (0.1 + 0.9 * (1 + np.cos(np.pi * t / steps)) / 2)
        for w, m, v, g in zip(weights, mean, var, gradients, strict=True):
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g * g
            w -= lr * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1.0e-7)
    return dict(
        model,
        weights=[w.tolist() for w in weights],
        training_seeds=sorted(training_seeds),
        refinement={
            "steps": steps,
            "spectral_weight": spectral_weight,
            "rate": rate,
            "seed": seed,
        },
    )
