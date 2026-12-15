"""Common-grid diagnostics for native C²-Ray in the 256 cMpc box."""

import numpy as np

from .c2ray_es_compare import BOX
from .c2ray_original import _power, _unmatched


def project(array, n):
    """Average an aligned, piecewise constant cube or cube history by overlap.

    The values are intensive. Convert cell totals to a density before use.
    The 1D edges are integers in units of box length divided by (m * n).
    Weighting each axis by overlap / target width conserves the box mean.
    """
    a = np.asarray(array, dtype=np.float64)
    if (
        a.ndim not in (3, 4)
        or a.size == 0
        or a.shape[-3:] != (a.shape[-1],) * 3
        or not np.isfinite(a).all()
        or type(n) is not int
        or n < 1
    ):
        raise ValueError("Expected finite cubic data and a positive target size")
    m = a.shape[-1]
    if n == m:
        return a
    source = np.arange(m + 1) * n
    target = np.arange(n + 1)[:, None] * m
    lo = np.maximum(source[:-1], target[:-1])
    hi = np.minimum(source[1:], target[1:])
    w = np.maximum(0, hi - lo) / m
    for axis in (-1, -2, -3):
        a = np.moveaxis(np.moveaxis(a, axis, -1) @ w.T, -1, axis)
    return a


def _fields(data, n):
    x, c, t = (
        np.asarray(data[key], dtype=np.float64)
        for key in ("xHI", "capacity", "temperature_K")
    )
    if (
        x.ndim != 3
        or c.shape != x.shape
        or t.shape != x.shape
        or not ((x >= 0) & (x <= 1)).all()
        or not (c > 0).all()
        or not (t > 0).all()
        or not np.isfinite(c).all()
    ):
        raise ValueError("Invalid neutral fraction, gas or temperature fields")
    b = project(x * c, n)
    return project(x, n), b, float(b.mean() / c.mean()), project(t, n)


def compare_fields(reference, other, n):
    """Measure other minus reference on n³ cells with the reference PS denominator.

    Volume averages define the neutral mask. Form B=xHI*(1+delta) at native
    resolution before projection, preserving unresolved density correlations.
    """
    x, a, mx, tx = _fields(reference, n)
    y, b, my, ty = _fields(other, n)
    # Reuse the standard primary-shell test with a common power-of-two unit.
    # Both projected B fields may exceed one, unlike the xHI arguments of _power.
    unit = np.ldexp(1.0, np.frexp(max(a.max(), b.max(), 1.0))[1])
    power = _power(a / unit, b / unit, np.full_like(x, unit), BOX)
    left, right = x > 0.9, y > 0.9
    return {
        "delta_volume_pp": 100 * float(y.mean() - x.mean()),
        "delta_mass_pp": 100 * (my - mx),
        "MAE_xHI": float(np.mean(abs(y - x))),
        "max_abs_delta_xHI": float(np.max(abs(y - x))),
        "delta_mean_T_K": float(np.mean(ty - tx)),
        "MAE_T_K": float(np.mean(abs(ty - tx))),
        "changed_neutral_grids": int(np.count_nonzero(left != right)),
        "missed_islands": _unmatched(left, right),
        "false_islands": _unmatched(right, left),
        "power_undefined": not power["primary_shells"]
        or power["normalized_defined"] != power["primary_shells"],
        **power,
    }
