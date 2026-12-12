"""Calibrate a common response curve from static exposure and neutral geometry.

Fixed activations of the spatial encoder enter learned per-H inventories.
The full-dose regression uses the same two frozen spatial predictors as the
periodic plane model. Only the native 8-cell pilot geometry is calibrated.
"""

from functools import partial

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from . import island_competition_inventory as competition
from . import island_exposure as encoder
from . import island_learned_inventory as base
from . import island_tail_inventory as planes

SCHEMA = "native-activation-inventory-v1"
_GEOMETRY = (6.5, 16.0, 8)
_KNOTS = np.array(
    [
        0.78,
        0.80,
        0.82,
        0.84,
        0.86,
        0.88,
        0.90,
        0.92,
        0.94,
        0.95,
        0.96,
        0.97,
        0.98,
        0.985,
        0.99,
        0.995,
        1.0,
        1.003,
        1.005,
        1.008,
        1.01,
        1.012,
        1.015,
        1.018,
        1.020,
        1.022,
        1.024,
        1.027,
        1.030,
        1.035,
        1.040,
        1.050,
    ]
)


# Fractional power of the reserve and mass. Near zero this approaches a
# logarithmic coordinate while allowing an exactly exhausted reference.
_POWER = 0.06
_KERNEL = (0.22, 0.20, 0.30)
_PRIOR_WEIGHT = 0.8
_PEAKS = slice(4, 27)


def _profile(s, c, fields, exposure=None):
    density = c / c.mean()
    unit = s / s.mean()
    if exposure is None:
        exposure = encoder.encode(s / c.mean(), density)
    thresholds, blocks = exposure
    if (
        thresholds.shape != c.shape
        or blocks.shape != (*c.shape, 6, 141, 5)
        or not np.isfinite(thresholds).all()
        or not np.isfinite(blocks).all()
    ):
        raise ValueError("Invalid scalar exposure features")
    values = np.stack([encoder.collapse(blocks, e).sum(0) for e in _KNOTS])
    return _features(
        planes._profile(s, c, fields, _GEOMETRY),
        unit,
        density,
        values,
    )


def _fit_group(rows, fields, directions, *, profile):
    rows = list(rows)
    if len(rows[0][1]) != 8 or rows[0][2] != _GEOMETRY:
        return None
    profiles, examples = [], []
    for i, (s, c, _, observations) in enumerate(rows):
        profiles.append(profile(s, c, fields))
        examples.extend((e, t, i) for e, t in observations)
    energy, tail, index = np.asarray(examples).T
    return _fit(energy, tail, np.asarray(profiles), index.astype(int), directions)


def fit(
    inventory_model,
    samples,
    *,
    training_seeds,
    field_model=None,
    directions=1536,
    _profile_fn=None,
):
    """Use validated full-dose training coevals at the fixed angular order."""
    if directions != 1536 or any(
        key in inventory_model for key in ("inverse", "tail", "activation")
    ):
        raise ValueError("Expected 1536 directions and original conditional checkpoint")
    result = competition.fit(
        inventory_model,
        samples,
        training_seeds=training_seeds,
        field_model=field_model,
        directions=directions,
        _head_builder=partial(_fit_group, profile=_profile_fn or _profile),
    )
    if result is inventory_model:
        return result
    local = result.pop("competition")
    heads = {key: h for key, h in local["heads"].items() if h is not None}
    if not heads:
        return inventory_model
    result["activation"] = {**local, "schema": SCHEMA, "heads": heads}
    return result


def curve(model, source, capacity, *, redshift, box_len, periods=8, exposure=None):
    """Reuse one activation tensor for every source rescaling and spatial update."""
    parent = model.copy()
    local = parent.pop("activation", None)
    geometry = {"redshift": redshift, "box_len": box_len, "periods": periods}
    key = base._geometry_key(len(capacity), box_len, redshift, periods)
    if local is None or key not in local["heads"]:
        return base.curve(parent, source, capacity, **geometry)
    if local.get("schema") != SCHEMA:
        raise ValueError("Unsupported activation inventory")
    prior = parent.pop("conditional")
    xs, ys, energy = base.curve(parent, source, capacity, **geometry)
    if not energy:
        return xs, ys, energy
    head = local["heads"][key]
    s, c = base._fields(source, capacity)
    if exposure is None:
        exposure = encoder.encode(s / c.mean(), c / c.mean())
    profile = _profile(s, c, [prior["field"], local["field"]], exposure)
    lo, hi = head["support"]
    extra = np.linspace(lo, hi, 1 + round((hi - lo) / 0.00025))
    grid = np.union1d(xs, extra[~np.isin(extra.round(14), xs.round(14))])
    inside = (grid >= lo - 1e-14) & (grid <= hi + 1e-14)
    reserve = np.interp(grid, xs, ys)
    reserve[inside] = _predict(head, grid[inside], profile)
    if "horizon" in local:
        from . import island_horizon

        reserve = island_horizon.refine(local["horizon"], grid, reserve, s, exposure[0])
    limit = model["completed_energy_per_H"].get(key)
    if limit is not None:
        reserve = np.minimum(reserve, np.maximum(limit - 1, grid - 1))
    reserve = np.maximum.accumulate(np.clip(reserve, 0, grid))
    absorbed = np.maximum.accumulate(np.minimum(1, grid - reserve))
    return grid, grid - absorbed, energy


def _features(profile, unit, density, values):
    """Collect a fixed response and summaries of the last neutral pockets."""
    e = _KNOTS[:, None, None, None]
    remaining = np.maximum(density - e * unit - values[..., 0], 0)
    axes = (1, 2, 3)
    raw = remaining.mean(axis=axes) + _KNOTS - 1
    b = remaining[_PEAKS]
    peaks = np.stack(
        [
            b.max(axis=axes),
            (b / density).max(axis=axes),
            (b > 0.1).mean(axis=axes),
            (b**0.4).mean(axis=axes),
            np.exp(-50 * b).mean(axis=axes),
        ],
        axis=1,
    )
    return np.r_[profile, peaks.ravel(), raw]


def _scale(profiles):
    """Allocate kernel variance to the two spatial groups and the late peaks."""
    scatter = np.maximum(profiles.std(axis=0), 1e-6)
    return (
        np.sqrt(7)
        * np.r_[
            0.45 * competition._scale(profiles[:, :130]),
            scatter[130:290] * np.sqrt(160),
            scatter[290:] * np.sqrt((profiles.shape[1] - 290) / 5),
        ]
    )


def _anchor(raw, coordinate):
    """Order the approximate inventories and evaluate them at signed differences."""
    reserve = np.maximum.accumulate(np.maximum(raw, 1e-10))
    m = np.minimum.accumulate(np.maximum(1 + reserve - _KNOTS, 1e-10)) ** _POWER
    r = reserve**_POWER
    return _PRIOR_WEIGHT * np.interp(coordinate, (r - m) / 0.04**_POWER, r + m)


def _fit(energy, tail, profiles, index, directions):
    split = profiles.shape[1] - len(_KNOTS)
    geometry, raw = profiles[:, :split], profiles[:, split:]
    if geometry.shape[1] != 405 or not np.isfinite(profiles).all():
        raise ValueError("Unexpected scalar exposure columns")
    mean = geometry[index].mean(axis=0)
    scale = _scale(geometry[index])
    normalized = (geometry - mean) / scale
    u, total = planes._encode(energy, tail, _POWER)
    prior = np.array(
        [_anchor(raw[i], point) for i, point in zip(index, u, strict=True)]
    )
    residual = total - prior
    intercept = float(residual.mean())
    sim = normalized @ normalized.T
    cov = planes._kernel(u[:, None] - u, sim[np.ix_(index, index)], *_KERNEL)
    cov.flat[:: len(cov) + 1] += planes._RIDGE
    alpha = cho_solve(cho_factor(cov), residual - intercept)
    return {
        "directions": directions,
        "support": [float(energy.min()), float(energy.max())],
        "profiles": normalized.tolist(),
        "index": index.tolist(),
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "coordinate": u.tolist(),
        "weights": alpha.tolist(),
        "intercept": intercept,
        "bounds": [float(total.min()), float(total.max())],
    }


def _predict(head, grid, profile):
    """Restore the activation prior and impose monotone reserve and absorption."""
    z = (profile[: -len(_KNOTS)] - head["mean"]) / head["scale"]
    similarity = (np.asarray(head["profiles"]) @ z)[head["index"]]
    x = np.linspace(-(0.25**_POWER), 0.06**_POWER, 1201)
    u = x / 0.04**_POWER
    k = planes._kernel(u[:, None] - head["coordinate"], similarity, *_KERNEL)
    total = (
        k @ head["weights"] + head["intercept"] + _anchor(profile[-len(_KNOTS) :], u)
    )
    total = np.clip(total, *head["bounds"])
    m = np.minimum.accumulate(np.maximum((total - x) / 2, 0) ** (1 / _POWER))
    r = np.maximum.accumulate(np.maximum((total + x) / 2, 0) ** (1 / _POWER))
    d = r - m
    return np.interp(grid - 1, d, r) + np.maximum(grid - 1 - d[-1], 0)
