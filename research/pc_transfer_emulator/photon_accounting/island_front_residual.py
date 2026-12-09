"""Estimate a finite-pulse spatial correction from one native illumination trajectory."""

import numpy as np
from scipy.ndimage import gaussian_filter


SCHEMA = "local-illumination-derivative-residual-v1"
RIDGE = 1.0


def _neighbours(field):
    return np.stack(
        [np.roll(field, offset, axis=axis) for offset in (-1, 1) for axis in range(3)]
    )


def _channels(history, index, upper, capacity, per_pivot):
    """Features at a fixed source normalization keep every yield on the same response curve."""
    x = history[index]
    gate = x * (1 - x)
    early = history[index - 2] - history[index - 1]
    before = history[index - 1] - x
    after = x - history[index + 1]
    late = history[index + 1] - history[index + 2]

    def rate(v):
        return np.arcsinh(per_pivot * v)

    yield gate
    yield gate * x
    yield gate * upper
    yield gate * np.tanh(np.log(capacity / capacity.mean()))
    yield gate * rate(before + after)
    yield gate * rate(after - before)
    yield gate * rate(before - early)
    yield gate * rate(late - after)
    yield gate * rate(after - 2 * before + early)
    yield gate * rate(late - 2 * after + before)
    yield gate * rate(np.maximum(0.0, upper - x))
    yield gate * rate(before + after) * (2 * x - 1)
    neighbours = _neighbours(x)
    mean = neighbours.mean(axis=0)
    high = neighbours.max(axis=0)
    yield gate * (x - mean)
    yield gate * (x - high)
    yield gate * (x - neighbours.min(axis=0))
    yield gate * neighbours.std(axis=0)
    yield gate * (x - gaussian_filter(x, 0.8, mode="wrap"))
    del neighbours
    change = history[index - 2] - history[index + 2]
    surroundings = _neighbours(change)
    typical = surroundings.mean(axis=0)
    yield gate * rate(typical)
    yield gate * rate(surroundings.max(axis=0))
    yield gate * rate(surroundings.min(axis=0))
    yield gate * rate(change - typical)
    yield gate * (x - high) * rate(after - before)
    yield gate * (x - mean) * rate(before + after)


def fit(samples, *, training_seeds):
    """Fit continuous residuals on the explicit source shapes and their reference-dose fields.

    Each record supplies seed, fixed-grid native history, central knot index,
    local upper bound, capacity, uncorrected delivered forecast, fine teacher
    and the number of spatial time intervals per training-pivot fluence.
    """
    allowed = set(training_seeds)
    gram = np.zeros((23, 23))
    rhs = np.zeros(23)
    weight = 0.0
    seen = set()
    for seed, history, index, upper, capacity, base, fine, per_pivot in samples:
        if seed not in allowed or seed in seen:
            raise ValueError(
                "Unregistered or duplicated spatial calibration realization"
            )
        if history.shape[1:] != capacity.shape or any(
            v.shape != capacity.shape for v in (upper, base, fine)
        ):
            raise ValueError("Spatial calibration geometry differs between fields")
        ids = (
            np.arange(fine.size)
            if fine.size <= 65536
            else np.random.default_rng(seed).choice(fine.size, 65536, replace=False)
        )
        raw = history[index].ravel()[ids]
        truth = fine.ravel()[ids]
        observed = truth - base.ravel()[ids]
        w = (
            (0.25 + np.exp(-0.5 * ((truth - 0.9) / 0.1) ** 2))
            * (raw > 0.015)
            * (raw < 0.999)
        )
        design = np.column_stack(
            [
                v.ravel()[ids]
                for v in _channels(history, index, upper, capacity, per_pivot)
            ]
        )
        gram += (design.T * w) @ design
        rhs += design.T @ (w * observed)
        weight += float(w.sum())
        seen.add(seed)
    if not weight or seen != allowed:
        raise ValueError(
            "Need active neutral transition grids for every calibration seed"
        )
    gram /= weight
    scales = np.maximum(np.sqrt(np.diag(gram)), 0.001)
    scaled = gram / np.outer(scales, scales)
    beta = (
        np.linalg.solve(scaled + RIDGE * np.eye(len(rhs)), rhs / weight / scales)
        / scales
    )
    return {
        "schema": SCHEMA,
        "coefficients": beta.tolist(),
        "training_seeds": sorted(seen),
        "ridge": RIDGE,
    }


def correction(model, history, index, upper, capacity, per_pivot=64.0):
    """Return the bounded increment to the native shielding readout before mass projection."""
    if model["schema"] != SCHEMA or not 2 <= index < len(history) - 2 or per_pivot <= 0:
        raise ValueError("Incompatible front calibration or exposure lattice")
    result = np.zeros_like(upper)
    for beta, v in zip(
        model["coefficients"],
        _channels(history, index, upper, capacity, per_pivot),
        strict=True,
    ):
        result += beta * v
    return np.clip(result, -0.025, 0.025)
