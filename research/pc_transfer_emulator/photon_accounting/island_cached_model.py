"""Predict 8L fields from a static encoder, source-only convolutions and MLPs.

Calibrate a positive inventory independently of morphology. Keep a pure
inventory ablation and compare two spatial objectives with the same inputs.
The optional spectral guard uses the calibrated static prediction as anchor.
"""

from dataclasses import replace
from functools import lru_cache

import numpy as np
from scipy.fft import irfftn, rfftn
from scipy.ndimage import gaussian_filter

from . import island_exposure_numpy as neural
from . import island_star_loss
from . import island_static_model as network
from . import island_static_transfer as transfer
from .island_sparse_pulse_audit import _geometry
from .island_spectral_guard import guard

SCHEMA = "static-8L-angular-star-v1"
MODES = ("pool", "calibrated", "angular", "singleton", "guarded")
SCALES = (2.0, 8.0)
COLUMNS = network.COLUMNS + 9 + 7 * len(SCALES)


def fit_inventory(points: list, *, alpha: float = 0.9, shift: float = 1.0e-6) -> dict:
    """Fit the intercept on (energy, reserve, reference reserve) triples."""
    data = np.asarray(points, float)
    if (
        data.ndim != 2
        or data.shape[1] != 3
        or not len(data)
        or not np.isfinite(data).all()
        or np.any(data < 0)
        or not np.isfinite([alpha, shift]).all()
        or min(alpha, shift) <= 0
    ):
        raise ValueError("Invalid reserve calibration")
    energy, base, reference = data.T
    floor = np.maximum(energy - 1.0, 0.0)
    x, y = (np.log(np.maximum(0.0, q - floor) + shift) for q in (base, reference))
    return {"alpha": alpha, "shift": shift, "intercept": float(np.mean(y - alpha * x))}


def inventory(fit: dict, energy: float, reserve: float) -> float:
    """Return the unabsorbed yield per H, including the unavoidable excess."""
    floor = max(energy - 1.0, 0.0)
    shift = fit["shift"]
    log_y = fit["intercept"] + fit["alpha"] * np.log(max(reserve - floor, 0.0) + shift)
    return float(np.clip(floor + max(0.0, np.exp(log_y) - shift), floor, energy))


@lru_cache(maxsize=4)
def _angular_filters(n: int) -> tuple:
    """Difference of two normalized, exponentially attenuated ray kernels.

    Weight by the chord in each cell. Skip the emitting cell on the first
    visit only and accumulate repeated periodic hits at their actual depth.
    These linear filters do not use propagated photons or target fields.
    """
    kernels = [np.zeros(n**3) for _ in SCALES]
    for directions, sign in ((96, -1), (384, 1)):
        start, offsets, _, length, weights = _geometry(n, 8, directions)
        count = np.diff(start)
        end = np.cumsum(length)
        radius = end - np.repeat(np.r_[0.0, end[start[1:-1] - 1]], count) - 0.5 * length
        weight = np.repeat(weights, count) * length
        weight[start[:-1]] = 0
        flat = np.ravel_multi_index(offsets.T, (n,) * 3)
        for kernel, scale in zip(kernels, SCALES, strict=True):
            mass = weight * np.exp(-radius / scale)
            kernel += (sign / mass.sum()) * np.bincount(
                flat, weights=mass, minlength=n**3
            )
    return tuple(rfftn(k.reshape((n,) * 3).astype("f")) for k in kernels)


def augment(
    field: network.Field, source: np.ndarray, capacity: np.ndarray
) -> network.Field:
    """Add periodic environments and angular contrast of emission and shielding."""
    n = len(capacity)
    if (
        source.shape != capacity.shape
        or capacity.shape != (n,) * 3
        or field.base.shape != source.shape
        or field.features.shape != (len(field.ids), network.COLUMNS)
    ):
        raise ValueError("Inconsistent geometry or static features")
    f = network.with_neighbors(field)
    d = f.density.astype("f")
    p = (source / capacity.mean(dtype=float)).astype("f")
    shield = (d * f.base).astype("f")
    excess = np.maximum(p - d, 0.0)
    contrasts = [rfftn(q) for q in (p, excess, shield)]
    features = [f.features]
    for scale, kernel in zip(SCALES, _angular_filters(n), strict=True):

        def smooth(q: np.ndarray, sigma: float = scale) -> np.ndarray:
            return gaussian_filter(q, sigma, mode="wrap").ravel()[f.ids]

        total = smooth(d)
        features.extend(
            [
                np.log(total),
                smooth(p) / total,
                smooth(excess) / total,
                smooth(shield) / total,
            ]
        )
        # Scale the small contrasts before the training standard-deviation floor.
        features.extend(
            10 * irfftn(spectrum * kernel, s=d.shape).ravel()[f.ids]
            for spectrum in contrasts
        )
    return replace(f, features=np.column_stack(features))


def fit(samples: list, *, steps: int = 3000) -> dict:
    """Fit two paired residual heads and one inventory law on training ICs only."""
    points = []
    for f, y in samples:
        ref = max(0.0, f.energy - 1.0 + np.mean(f.density * y))
        points.append((f.energy, f.reserve, ref))
    head = {"schema": SCHEMA, "inventory": fit_inventory(points), "steps": steps}
    rows = [f.training_row(y) for f, y in samples]
    for name, weight in (("angular", 0.0), ("singleton", 0.1)):
        head[name] = neural.fit(
            rows,
            columns=COLUMNS,
            steps=steps,
            extra_batch=island_star_loss.sampler(samples, weight=weight),
        )
    return head


def predict_all(head: dict, field: network.Field) -> dict:
    """Decode all ablations at identical input, with no reference statistics."""
    if head.get("schema") != SCHEMA or field.features.shape[1] != COLUMNS:
        raise ValueError("Expected an augmented 8L field and trained head")
    budget = inventory(head["inventory"], field.energy, field.reserve)
    result = {
        "pool": network.project(field, field.base, field.reserve),
        "calibrated": network.project(field, field.base, budget),
    }
    for method in ("angular", "singleton"):
        raw = network.residual(head[method], field)
        result[method] = network.project(field, raw, budget)
    result["guarded"] = guarded(field, result["calibrated"], result["singleton"])
    return result


def guarded(field: network.Field, anchor: tuple, candidate: tuple) -> tuple:
    """Limit the shell-power change relative to the same-budget anchor."""
    x0, audit = anchor
    x1 = candidate[0]
    x, stats = guard(x0, x1, field.density, 2.0 * len(x0))
    gap = abs(field.energy - np.mean((1 - x) * field.density) - audit["reserve"])
    return x, {
        **audit,
        "spectral_guard": stats,
        "relative_photon_residual": float(gap / field.energy if field.energy else gap),
    }


def predict(
    head: dict,
    source: np.ndarray,
    capacity: np.ndarray,
    *,
    mode: str = "guarded",
    threads: int = 1,
) -> tuple:
    """Run the fixed L256 z=6.5 experiment on new native fields without a cache."""
    if source.shape != (128,) * 3 or mode not in MODES or head.get("schema") != SCHEMA:
        raise ValueError("Expected an L256 8L model and valid mode")
    field = transfer._encode(source, capacity, threads)
    return predict_all(head, augment(field, source, capacity))[mode]
