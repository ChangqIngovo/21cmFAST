"""Limit a projected neutral-field correction using its anchor power alone."""

import math

import numpy as np

from research.pc_field_emulator.evaluation import _cube, _shell_geometry


def _step(power: np.ndarray, cross: np.ndarray, delta: np.ndarray, tol: float) -> float:
    """Intersect quadratic shell constraints, allowing disconnected feasible sets."""
    if np.all(abs(cross + delta) <= tol * power):
        return 1.0
    # Leave roundoff room when a root, rather than the endpoint, limits the step.
    tol *= 1 - 1e-12
    step = 1.0
    forbidden = []
    for p, b, a in zip(power, cross, delta, strict=True):
        if a == 0:
            continue
        if p == 0:
            return 0.0
        # The power change at t is a*t**2 + b*t. Scale before taking roots.
        scale = max(a, abs(b), p)
        a, b, limit = a / scale, b / scale, tol * (p / scale)
        if a + b > limit:
            root = math.sqrt(b * b + 4 * a * limit)
            upper = (root - b) / (2 * a) if b <= 0 else 2 * limit / (root + b)
            step = min(step, upper)
        if b < 0 and b * b > 4 * a * limit:
            q = (math.sqrt(b * b - 4 * a * limit) - b) / 2
            forbidden.append((q / a, limit / q))

    # A negative cross term can lower power too far, then restore it.
    for high, low in sorted(forbidden, reverse=True):
        if low < step < high:
            step = low
    return float(step)


def guard(
    anchor: np.ndarray,
    candidate: np.ndarray,
    density: np.ndarray,
    box_len: float,
    *,
    tolerance: float = 0.015,
) -> tuple[np.ndarray, dict[str, float]]:
    """Find the largest convex step respecting every nonzero shell through Nyquist.

    Parameters
    ----------
    anchor, candidate
        Projected neutral fractions with common cell bounds and hydrogen mass.
    density
        Positive hydrogen density on the same cubic grid.
    box_len
        Comoving box length in cMpc.
    tolerance
        Maximum absolute fractional power change of density times neutral fraction.
        A shell with zero anchor power must stay empty.

    Returns
    -------
    tuple
        Mixed neutral fraction and the step and maximum relative power change.
    """
    if (
        not np.isfinite(box_len)
        or box_len <= 0
        or not np.isfinite(tolerance)
        or tolerance < 0
    ):
        raise ValueError(
            "Expected a positive box length and nonnegative finite tolerance"
        )
    if any(np.iscomplexobj(x) for x in (anchor, candidate, density)):
        raise ValueError("All fields must be real")
    x, y, d = (
        _cube(anchor, "Anchor"),
        _cube(candidate, "Candidate"),
        _cube(density, "Density"),
    )
    if x.shape != y.shape or x.shape != d.shape or np.min(d) <= 0:
        raise ValueError("Expected matching grids and positive density")
    if min(x.min(), y.min()) < 0 or max(x.max(), y.max()) > 1:
        raise ValueError("Neutral fractions must lie in [0, 1]")
    d = d / d.max()
    if abs(np.average(y - x, weights=d)) > 1e-10:
        raise ValueError("Projections must have the same density-weighted mass")

    eligible, labels, weights, occupied, _ = _shell_geometry(len(x), box_len)

    def transform(field: np.ndarray) -> np.ndarray:
        return np.fft.rfftn(field - field.mean())[eligible]

    def shell(values: np.ndarray) -> np.ndarray:
        return np.bincount(labels, weights=weights * values)[occupied]

    base = transform(d * x)
    direction = transform(d * (y - x))
    # A common scale cancels in the ratios and avoids squaring tiny amplitudes.
    amplitude = max(abs(base).max(), abs(direction).max(), np.finfo(float).tiny)
    base /= amplitude
    direction /= amplitude
    power = shell(abs(base) ** 2)
    cross = 2 * shell((base.conj() * direction).real)
    delta = shell(abs(direction) ** 2)
    t = _step(power, cross, delta, tolerance)
    diff = np.abs(t * (cross + t * delta))
    change = np.divide(diff, power, out=np.zeros_like(diff), where=power > 0)
    mixed = x + t * (y - x) if t <= 0.5 else y + (1 - t) * (x - y)
    return mixed, {"step": t, "max_relative_change": float(change.max())}
