"""Continuous ordered-arrival correction and its mass-conserving projection."""
import numpy as np

from .projection import project


def fit(samples):
    """Fit one neutral-fraction correction using the finite teacher's time convention."""
    rows, labels = [], []
    for description, teacher in samples:
        if description is None:
            continue
        indices, base, design, _ = description
        active = base > .70
        if not active.any():
            continue
        front = base[active]
        # Give each snapshot equal footing and emphasize continuous errors
        # near the neutral-island threshold without creating class labels.
        weight = np.sqrt((.1 + np.exp(-((front-.9)/.12)**2)) / len(front))
        rows.append(design[active] * weight[:, None])
        labels.append((teacher.flat[indices[active]] - front) * weight)
    if not rows:
        return None
    rows.append(1.e-4 * np.eye(8))
    labels.append(np.zeros(8))
    return np.linalg.lstsq(np.vstack(rows), np.concatenate(labels), rcond=None)[0]


def anchors(description, weights, upper):
    """Return the sparse fraction of each protected cell and its calibrated contribution."""
    if description is None or weights is None:
        return None
    ix, base, design, strength = description
    share = strength * np.clip((base-.67)/.15, 0., 1.)
    value = np.clip(base + design @ weights, 0., upper.flat[ix])
    return ix, share, share*value


def distribute(raw, capacity, target, upper, anchor, *, return_vjp=False):
    """Allocate the independent global inventory while respecting calibrated local bounds.

    At each sparse site the angular readout supplies a fraction of the cell.
    The remaining fraction participates in the global projection. An infeasible
    set of local shares falls back to the calibrated field's unrestricted
    projection. The native inventory and fitted angular readout are fixed in
    the pullback to the spatial MLP.
    """
    if anchor is None:
        if target is not None:
            return project(raw,capacity,target,upper,return_vjp=return_vjp)
        return (raw, lambda g: g) if return_vjp else raw
    ix, share, lower = anchor
    variable = np.array(raw, dtype=np.float64, copy=True, order="C")
    variable.flat[ix] *= 1.-share
    pullback = None
    if target is not None:
        room = np.array(upper, dtype=np.float64, copy=True, order="C")
        room.flat[ix] *= 1.-share
        total = np.sum(capacity, dtype=np.float64)
        charge = np.sum(capacity.flat[ix]*lower, dtype=np.float64)/total
        wanted = target-charge
        maximum = np.sum(capacity*room, dtype=np.float64)/total
        if 0. <= wanted <= maximum:
            result = project(variable,capacity,wanted,room,return_vjp=return_vjp)
            if return_vjp:
                variable,pullback = result
            else:
                variable = result
            variable.flat[ix] += lower
        else:
            variable.flat[ix] += lower
            result = project(variable,capacity,target,upper,return_vjp=return_vjp)
            if return_vjp:
                variable,pullback = result
            else:
                variable = result
    else:
        variable.flat[ix] += lower
    if not return_vjp:
        return variable

    def backward(g):
        grad = np.array(pullback(g) if pullback is not None else g, copy=True, order="C")
        grad.flat[ix] *= 1.-share
        return grad
    return variable,backward
