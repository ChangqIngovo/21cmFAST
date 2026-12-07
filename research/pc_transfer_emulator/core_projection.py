"""Mass projection with explicitly measured feasibility for a proposed high-neutral mask."""

import numpy as np

from research.pc_analytic_emulator.late_campaign.neural_runtime.projection import project


def preserve_mask(raw, capacity, target, upper, *, threshold=0.9):
    """Preserve the proposed strict-threshold mask whenever the inventory allows it.

    Returns the projected field and whether the mask-preserving interval
    contains the requested mass. The caller supplies the independently
    predicted atom-weighted neutral inventory.
    """
    r, c, u = (np.asarray(a, dtype=np.float64) for a in (raw, capacity, upper))
    if (r.ndim != 3 or r.shape != c.shape or r.shape != u.shape or not r.size
            or not all(np.isfinite(a).all() for a in (r, c, u)) or not np.isfinite(target)
            or np.min(c) <= 0. or np.min(u) < 0. or np.max(u) > 1.
            or not 0. <= target <= 1. or not 0. < threshold < 1.):
        raise ValueError("Expected a finite proposal, physical inventory and strict threshold")
    y = np.clip(r, 0., u)
    high = y > threshold
    lower = np.where(high, np.nextafter(threshold, 1.), 0.)
    ceiling = np.where(high, u, np.minimum(u, threshold))
    weights = c / np.sum(c, dtype=np.float64)
    floor_mass = float(np.sum(weights*lower))
    max_mass = float(np.sum(weights*ceiling))
    if target < floor_mass or target > max_mass:
        return project(y, c, target, u), False
    y = lower + project(y - lower, c, max(0.,target - floor_mass), ceiling - lower)
    return np.minimum(ceiling, y), True
