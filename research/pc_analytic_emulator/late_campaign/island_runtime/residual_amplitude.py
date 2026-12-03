"""Calibrate the continuous amplitude of the frozen neutral field at its existing spatial ranks."""
import numpy as np

from . import residual_model


SCHEMA = "frozen-continuous-amplitude-v1"
LEVELS = np.linspace(0., 1., 257)


def _table(frozen, teacher):
    # Include the extremes down to one cell even when the entire high end of
    # the CDF is contained in a handful of grid cells.
    n = frozen.size
    tail = np.geomspace(1. / n, .1, 90)
    p = np.unique(np.clip(np.r_[0., tail, np.linspace(0., 1., 129), 1.-tail, 1.], 0., 1.))
    x = np.quantile(frozen, p)
    y = np.quantile(teacher, p)
    distinct, first, counts = np.unique(x, return_index=True, return_counts=True)
    values = (y[first] + y[first + counts - 1]) / 2.
    active = distinct > 0.
    if not np.any(active):
        return LEVELS.copy()
    distinct = np.r_[0., distinct[active]]
    values = np.r_[0., values[active]]
    # Extrapolate a signed offset above the largest frozen training value
    # rather than imposing its maximum on another realization.
    return np.clip(LEVELS + np.interp(LEVELS, distinct, values-distinct), 0., 1.)


def fit(samples):
    """Fit paired full-distribution quantile transfers, conditional on frozen neutral mass."""
    stages, tables, shape = [], [], None
    for native, source, cap, truth, frozen in samples:
        x, _, cap = residual_model._arrays(native, source, cap)
        frozen, truth = map(np.asarray, (frozen, truth))
        if any(a.shape != x.shape or not np.isfinite(a).all() or a.min() < 0. or a.max() > 1.
               for a in (frozen, truth)):
            raise ValueError("Expected aligned continuous frozen and teacher neutral fractions")
        if shape is not None and shape != x.shape:
            raise ValueError("Training grids must have the same shape")
        shape = x.shape
        stages.append(float(np.sum(frozen * cap) / np.sum(cap)))
        tables.append(_table(frozen, truth))
    if shape is None:
        raise ValueError("No training snapshots")
    stages = np.asarray(stages)
    unique = np.unique(stages)
    tables = np.asarray(tables)
    return dict(schema=SCHEMA, shape=list(shape), snapshots=len(stages), stages=unique.tolist(),
                maps=[tables[stages == q].mean(axis=0).tolist() for q in unique])


def _map(model, q):
    # The width of the late residual changes rapidly for q << 1. Interpolate
    # in log neutral mass, keeping any zero-budget endpoint as a separate case.
    all_q = np.asarray(model["stages"])
    tables = np.asarray(model["maps"])
    if tables.shape != (len(all_q), len(LEVELS)) or not np.isfinite(tables).all():
        raise ValueError("Invalid amplitude calibration")
    positive = all_q > 0.
    if q <= 0. or not positive.any():
        return LEVELS
    knots, rows = np.log(all_q[positive]), tables[positive]
    z = np.log(q)
    if z <= knots[0]:
        # Fade to the parent outside the range of trained inventories.
        w = max(0., 1. - (knots[0]-z)/np.log(2.))
        return LEVELS + w*(rows[0] - LEVELS)
    if z >= knots[-1]:
        w = max(0., 1. - (z-knots[-1])/np.log(2.))
        return LEVELS + w*(rows[-1] - LEVELS)
    idx = np.searchsorted(knots, z, side="right")
    w = (z - knots[idx-1])/(knots[idx]-knots[idx-1])
    return (1.-w)*rows[idx-1] + w*rows[idx]


def _match_budget(field, capacity, target, upper):
    # A downward budget adjustment removes neutral atoms preferentially from
    # weakly neutral sites. The subtraction vanishes continuously at the peak.
    # Heterogeneous local physical upper bounds are enforced before this step.
    field = np.clip(field, 0., 1. if upper is None else upper)
    m = float(np.sum(capacity * field))
    total = np.sum(capacity)
    wanted = target * total
    if 0. < wanted < m:
        active = field > 0.
        f, cap = field[active], capacity[active]
        response = f * (1. - f / f.max())**2
        slope = np.sum(cap * response)
        # Solve the continuous, monotone piecewise-linear removal under clipping.
        # Any small remainder, or a budget below the mass of tied maxima,
        # passes to the common exact physical projection.
        factor = 0.
        for _ in range(12):
            if slope <= 0. or m - wanted <= 4.e-15*total:
                break
            factor += (m-wanted)/slope
            corrected = np.maximum(0., f - factor*response)
            field[active] = corrected
            m = float(np.sum(cap * corrected))
            slope = np.sum(cap * response, where=corrected > 0.)
    return residual_model.project_mass(field, capacity, target, upper=upper)


def predict(model, native_xhi, source, capacity, frozen_xhi, target_mass, *, upper=None):
    x, _, cap = residual_model._arrays(native_xhi, source, capacity)
    f = np.asarray(frozen_xhi)
    if (model.get("schema") != SCHEMA or model["shape"] != list(x.shape) or
            f.shape != x.shape or not np.isfinite(f).all() or f.min() < 0. or f.max() > 1.):
        raise ValueError("Invalid frozen input or model geometry")
    q = float(np.sum(f * cap) / np.sum(cap))
    mapped = np.interp(f, LEVELS, _map(model, q))
    return _match_budget(mapped, cap, target_mass, upper)
