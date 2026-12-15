"""Periodic, volume-weighted one-sided free paths in a voxelized phase.

This is a geometric measure of bubble or island morphology. A path ends
at the first face into the other phase, independent of any gas opacity.
"""

from __future__ import annotations

import numpy as np


def _sample(mask, rays, seed):
    """Common random numbers across maps, with uniform origins in each phase."""
    rng = np.random.default_rng(seed)
    candidates = rng.integers(mask.size, size=rays)
    active = np.flatnonzero(mask)
    # Keep the *same* origin if it lies in both masks. Draw a fallback for
    # every ray so later deviates do not depend on the number rejected.
    fallback = active[(rng.random(rays) * active.size).astype(np.intp)]
    origins = np.where(mask.flat[candidates], candidates, fallback)
    cells = np.column_stack(np.unravel_index(origins, mask.shape))
    offsets = rng.random((rays, 3))
    mu = rng.uniform(-1, 1, rays)
    phi = rng.uniform(0, 2 * np.pi, rays)
    transverse = np.sqrt(1 - mu**2)
    directions = np.column_stack(
        (transverse * np.cos(phi), transverse * np.sin(phi), mu)
    )
    return cells, offsets, directions


def _paths(mask, cells, offsets, directions):
    """Distances in grid spacings, right censored at one box length."""
    n = len(mask)
    steps = np.sign(directions).astype(np.intp)
    speed = np.abs(directions)
    # A zero component never crosses a face.
    stride = np.divide(1.0, speed, out=np.full_like(speed, np.inf), where=speed > 0)
    first = np.where(directions > 0, 1 - offsets, offsets)
    next_face = np.divide(
        first, speed, out=np.full_like(speed, np.inf), where=speed > 0
    )
    live = np.arange(len(cells))
    lengths = np.full(len(cells), float(n))
    while live.size:
        distance = next_face.min(axis=1)
        # At an edge or corner enter the diagonal cell in a single event.
        hit = next_face == distance[:, None]
        cells = (cells + steps * hit) % n
        inside = mask[tuple(cells.T)]
        lengths[live[~inside]] = np.minimum(distance[~inside], n)
        keep = inside & (distance < n)
        live = live[keep]
        cells = cells[keep]
        steps = steps[keep]
        next_face = (next_face + np.where(hit, stride, 0.0))[keep]
        stride = stride[keep]
    return lengths


def mfp(mask, box_len=256.0, *, rays=16384, seed=107031):
    """Sample isotropic rays from uniform points of a boolean phase mask.

    Use the same seed and number of rays to pair different maps. Radii are
    in cMpc. Survival gives P(R >= r) at the bin edges. The restricted mean
    is E[min(R, L)]. Neither the log density nor the short-path underflow
    includes censored paths. Both use all launched rays as the denominator.
    Empty masks have no conditional distribution.
    """
    mask = np.asarray(mask)
    if (
        mask.dtype != np.bool_
        or mask.ndim != 3
        or mask.shape != (len(mask),) * 3
        or not len(mask)
    ):
        raise ValueError("Expected a nonempty cubic boolean phase mask")
    if not np.isfinite(box_len) or box_len <= 0 or type(rays) is not int or rays < 1:
        raise ValueError("Expected positive box length and positive integer ray count")
    result = {
        "phase_fraction": float(mask.mean()),
        "rays": 0,
        "censored_fraction": None,
        "restricted_mean_cMpc": None,
        "radius_cMpc": [],
        "survival": [],
        "log_centres_cMpc": [],
        "dP_dlnR": [],
        "underflow_fraction": None,
    }
    if not mask.any():
        return result
    n = len(mask)
    if mask.all():
        lengths = np.full(rays, float(n))
    else:
        lengths = _paths(mask, *_sample(mask, rays, seed))
    edges = np.geomspace(n / 1024, n, 51)
    below = np.searchsorted(np.sort(lengths), edges, side="left")
    scale = float(box_len) / n
    result.update(
        rays=rays,
        censored_fraction=float((rays - below[-1]) / rays),
        restricted_mean_cMpc=float(lengths.mean() * scale),
        radius_cMpc=(edges * scale).tolist(),
        survival=((rays - below) / rays).tolist(),
        log_centres_cMpc=(np.sqrt(edges[:-1] * edges[1:]) * scale).tolist(),
        dP_dlnR=(np.diff(below) / (rays * np.diff(np.log(edges)))).tolist(),
        underflow_fraction=float(below[0] / rays),
    )
    return result
