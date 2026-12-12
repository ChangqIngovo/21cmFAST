"""Regress the two positive inventories as a parametric curve in photon yield.

Let R be unabsorbed photons per H, M the neutral mass fraction and E emitted
photons per H. Conservation fixes E = 1 + R - M. Learn a smooth log sum of
fractional powers as a function of their signed difference. At inference
the entire curve is generated from the native grids before E is queried.
"""

from collections import defaultdict
from hashlib import sha256

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from . import island_competition_inventory as competition
from . import island_conditional_inventory as conditional
from . import island_learned_inventory as base
from . import island_survival_inventory as survival

SCHEMA = "native-inverse-inventory-v1"
_EXPONENT = 0.15
_SCALE = 0.04**_EXPONENT


def _encode(energy, tail):
    # Recover the larger entry by addition to preserve near-zero neutral mass.
    t = np.maximum(tail, 1e-16)
    m = (t + np.maximum(1 - energy, 0)) ** _EXPONENT
    r = (t + np.maximum(energy - 1, 0)) ** _EXPONENT
    return (r - m) / _SCALE, np.log(r + m)


def _kernel(delta, similarity):
    return (
        np.exp(-0.5 * (delta / 0.45) ** 2)
        + np.exp(-0.5 * (delta / 0.3) ** 2) * similarity
    )


def _fit_head(head, observations):
    """Reuse the validated competition features and fit an independent curve."""
    energy, tail = np.asarray(observations).T
    if not np.array_equal(energy, head["energies"]):
        raise ValueError("Competition profiles and inverse targets are not aligned")
    u, response = _encode(energy, tail)
    centres = np.asarray(head["centres"]) / 0.45
    intercept = float(response.mean())
    covariance = _kernel(u[:, None] - u, 0.3**2 * (centres @ centres.T))
    covariance.flat[:: len(u) + 1] += 0.03
    alpha = cho_solve(cho_factor(covariance), response - intercept)
    return {
        **head,
        "coordinate": u.tolist(),
        "weights": alpha.tolist(),
        "intercept": intercept,
        "bounds": [float(response.min()), float(response.max())],
    }


def _observations(rows, heads):
    # The frozen CNNs are evaluated once per normalized source. Preserve the
    # same first-occurrence order when gathering scalar labels for each cube.
    groups = defaultdict(dict)
    for row in rows:
        key = base._geometry_key(
            len(row["c"]), row["box_len"], row["redshift"], row["periods"]
        )
        if key not in heads:
            continue
        s, c = base._fields(row["s"], row["c"])
        energy = float(s.sum(dtype=np.longdouble) / c.sum(dtype=np.longdouble))
        lo, hi = conditional._MIN, conditional._MAX
        if not lo - 8 * np.spacing(lo) <= energy <= hi + 8 * np.spacing(hi):
            continue
        tail, _ = survival._observation(row, energy, c)
        digest = sha256(np.round(s / s.mean(), 10).tobytes())
        digest.update(c.tobytes())
        groups[key].setdefault(digest.digest(), []).append((energy, tail))
    return {
        key: [pair for series in cubes.values() for pair in series]
        for key, cubes in groups.items()
    }


def fit(inventory_model, samples, *, training_seeds, field_model=None, directions=1536):
    """Fit the inverse law on exactly the competition head's training coevals."""
    if "inverse" in inventory_model:
        raise ValueError("Expected the original conditional checkpoint")
    rows = []

    def capture():
        for row in samples:
            if row.get("directions") == directions and row.get("doses", 32) == 32:
                rows.append(row)
            yield row

    calibrated = competition.fit(
        inventory_model,
        capture(),
        training_seeds=training_seeds,
        field_model=field_model,
        directions=directions,
    )
    if calibrated is inventory_model:
        return inventory_model
    model = calibrated.copy()
    local = model.pop("competition")
    if local.get("schema") != competition.SCHEMA:
        raise ValueError("Unexpected competition profile convention")
    targets = _observations(rows, local["heads"])
    heads = {key: _fit_head(head, targets[key]) for key, head in local["heads"].items()}
    model["inverse"] = {"schema": SCHEMA, "field": field_model, "heads": heads}
    return model


def _predict(head, grid, profile):
    # A common parameter grid extends beyond both ends of the calibration.
    # It is independent of the source amplitude and requested output knots.
    x = np.linspace(-(0.25**_EXPONENT), 0.06**_EXPONENT, 1201)
    z = (profile - head["mean"]) / head["scale"]
    similarity = (np.asarray(head["centres"]) @ z) * (0.3 / 0.45) ** 2
    k = _kernel(x[:, None] / _SCALE - head["coordinate"], similarity)
    total = np.exp(np.clip(k @ head["weights"] + head["intercept"], *head["bounds"]))
    m = np.maximum((total - x) / 2, 0) ** (1 / _EXPONENT)
    r = np.maximum((total + x) / 2, 0) ** (1 / _EXPONENT)
    # Enforce both inventory orders before inverting E(x). A flat segment
    # can only occur when both entries are constant.
    neutral, reserve = np.minimum.accumulate(m), np.maximum.accumulate(r)
    difference = reserve - neutral
    return np.interp(grid - 1, difference, reserve) + np.maximum(
        grid - 1 - difference[-1], 0
    )


def curve(model, source, capacity, *, redshift, box_len, periods=8):
    """Interpolate the ordered inverse fit over the measured energy interval."""
    parent = model.copy()
    local = parent.pop("inverse", None)
    geometry = {"redshift": redshift, "box_len": box_len, "periods": periods}
    key = base._geometry_key(len(capacity), box_len, redshift, periods)
    if local is None or key not in local["heads"]:
        return base.curve(parent, source, capacity, **geometry)
    if local.get("schema") != SCHEMA:
        raise ValueError("Unsupported inverse inventory")
    prior = parent.pop("conditional")
    xs, ys, energy = base.curve(parent, source, capacity, **geometry)
    if not energy:
        return xs, ys, energy
    head = local["heads"][key]
    s, c = base._fields(source, capacity)
    shape = competition._profile(
        s, c, [prior["field"], local["field"]], (redshift, box_len, periods)
    )
    lo, hi = head["support"]
    extra = np.linspace(lo, hi, 1 + round((hi - lo) / 0.00025))
    grid = np.union1d(xs, extra[~np.isin(extra.round(14), xs.round(14))])
    inside = (grid >= lo - 1e-14) & (grid <= hi + 1e-14)
    reserve = np.interp(grid, xs, ys)
    reserve[inside] = _predict(head, grid[inside], shape)
    limit = model["completed_energy_per_H"].get(key)
    if limit is not None:
        reserve = np.minimum(reserve, np.maximum(limit - 1, grid - 1))
    reserve = np.maximum.accumulate(np.clip(reserve, 0, grid))
    absorbed = np.maximum.accumulate(np.minimum(1, grid - reserve))
    return grid, grid - absorbed, energy
