"""Infer the last neutral mass from source-weighted periodic slab coverage.

Two frozen spatial predictors provide five maps with common mass across
coevals. Plane averages quantify whether light is concentrated in clear
layers of the periodic box. The statistics are invariant under reflections
and permutations of axes. No emission history is required at inference.

For a positive power a, regress R**a + M**a on the signed difference
R**a - M**a. Inverting the ordered curves gives reserve R and mass M at
the same emitted yield E = 1 + R - M. Average two forecasts in R units.
"""

import numpy as np
from scipy.linalg import cho_factor, cho_solve

from . import island_competition_inventory as competition
from . import island_distilled_field as cnn
from . import island_learned_inventory as base
from . import island_survival_inventory as survival
from .island_front_model import _capped_odds

SCHEMA = "native-plane-inventory-v1"
_PROBES = ((0.84, 0.16), (0.94, 0.061), (0.97, 0.033), (0.99, 0.016), (1.018, 0.001))
# exponent, background bandwidth, feature bandwidth, amplitude, slab weight
# A zero in the final column selects the separately normalized peak profile.
_MEMBERS = ((0.17, 0.28, 0.27, 0.42, 0.0), (0.22, 0.30, 0.35, 0.40, 5.0))
_RIDGE = 0.03


def _planes(a):
    return np.stack([a.mean(axis=ax) for ax in ((0, 1), (0, 2), (1, 2))])


def _coverage(brightness, emitters):
    """Soft opacity across three neighboring planes in either orientation."""
    columns = []
    for strength in (5, 30):
        cover = _planes(-np.expm1(-strength * brightness))
        sides = [
            (cover + 2 * np.roll(cover, d, 1) + np.roll(cover, 2 * d, 1)) / 4
            for d in (-1, 1)
        ]
        for depth in (5, 15):
            clear = (np.exp(-depth * sides[0]) + np.exp(-depth * sides[1])) / 2
            lit = clear * emitters
            columns.extend(
                [clear.mean(), lit.mean(), np.sqrt((lit**2).mean()), lit.mean(1).max()]
            )
    return columns


def _profile(s, c, fields, geometry):
    """Reuse the same four CNN probes for the competition and plane summaries."""
    source, density = s / s.mean(), c / c.mean()
    weights = [[np.asarray(w, np.float32) for w in f["weights"]] for f in fields]
    emitters = _planes(source)
    moments, local, planes = {}, [], []
    for e, mass in _PROBES:
        features, upper = cnn._native(source * e, density, *geometry)
        moments[e] = []
        for params in weights:
            logits = cnn._forward(features, params).astype(np.float64)
            b = density * _capped_odds(logits, upper, density, mass)
            planes.extend(_coverage(b, emitters))
            if e in competition._PROBES:
                moments[e].extend(survival._moments(logits, upper, density))
            if e == 0.97:
                local.extend(competition._competition(logits, upper, source, density))
    return np.concatenate(
        [
            moments[0.94], moments[1.018], survival._source_bias(s, c),
            moments[0.97], moments[0.99], local, planes,
        ]
    )


def _scale(profiles, slab_weight):
    """Normalize each group on training rows, preserving its total kernel weight."""
    spread = np.maximum(profiles.std(axis=0), 1e-6)
    if slab_weight:
        return np.sqrt(1 + slab_weight) * np.r_[
            0.45 * competition._scale(profiles[:, :130]),
            spread[130:] * np.sqrt(160 / slab_weight),
        ]
    sizes = np.array([28, 28, 8, 28, 28, 10, 64, 64, 32])
    weights = np.array([0.5, 3, 0.5, 0.5, 5, 1, 1, 1, 2])
    return spread * np.repeat(np.sqrt(sizes * weights.sum() / weights), sizes)


def _encode(energy, tail, exponent):
    t = np.maximum(tail, 1e-16)
    m = (t + np.maximum(1 - energy, 0)) ** exponent
    r = (t + np.maximum(energy - 1, 0)) ** exponent
    return (r - m) / 0.04**exponent, r + m


def _kernel(delta, similarity, width, length, amplitude):
    return np.exp(-0.5 * (delta / width) ** 2) + (
        amplitude**2 * np.exp(-0.5 * (delta / length) ** 2) * similarity
    )


def _member(energy, tail, profiles, index, spec):
    exponent, width, length, amplitude, slab_weight = spec
    u, total = _encode(energy, tail, exponent)
    intercept = float(total.mean())
    scale = _scale(profiles[index], slab_weight)
    norm = profiles / scale
    sim = norm @ norm.T
    cov = _kernel(
        u[:, None] - u, sim[np.ix_(index, index)], width, length, amplitude
    )
    cov.flat[:: len(u) + 1] += _RIDGE
    alpha = cho_solve(cho_factor(cov), total - intercept)
    return {
        "exponent": exponent,
        "kernel": [width, length, amplitude],
        "coordinate": u.tolist(),
        "scale": scale.tolist(),
        "weights": alpha.tolist(),
        "intercept": intercept,
        "bounds": [float(total.min()), float(total.max())],
    }


def _fit_group(rows, fields, directions):
    profiles, examples = [], []
    for i, (s, c, geometry, observations) in enumerate(rows):
        profiles.append(_profile(s, c, fields, geometry))
        examples.extend((e, t, i) for e, t in observations)
    energy, tail, index = np.asarray(examples).T
    index = index.astype(int)
    profiles = np.asarray(profiles)
    mean = profiles[index].mean(axis=0)
    profiles -= mean
    return {
        "directions": directions,
        "mean": mean.tolist(),
        "profiles": profiles.tolist(),
        "index": index.tolist(),
        "support": [float(energy.min()), float(energy.max())],
        "members": [_member(energy, tail, profiles, index, spec) for spec in _MEMBERS],
    }


def fit(inventory_model, samples, *, training_seeds, field_model=None, directions=1536):
    """Fit only on validated 32-dose labels at the specified quadrature order."""
    if "inverse" in inventory_model or "tail" in inventory_model:
        raise ValueError("Expected the original conditional checkpoint")
    result = competition.fit(
        inventory_model,
        samples,
        training_seeds=training_seeds,
        field_model=field_model,
        directions=directions,
        _head_builder=_fit_group,
    )
    if result is inventory_model:
        return result
    local = result.pop("competition")
    result["tail"] = {**local, "schema": SCHEMA}
    return result


def _predict(member, grid, products, index):
    """Invert one parametric response after imposing both physical orders."""
    a = member["exponent"]
    x = np.linspace(-(0.25**a), 0.06**a, 1201)
    similarity = (products @ (1 / np.square(member["scale"])))[index]
    k = _kernel(
        x[:, None] / 0.04**a - member["coordinate"], similarity, *member["kernel"]
    )
    total = np.clip(k @ member["weights"] + member["intercept"], *member["bounds"])
    m = np.minimum.accumulate(np.maximum((total - x) / 2, 0) ** (1 / a))
    r = np.maximum.accumulate(np.maximum((total + x) / 2, 0) ** (1 / a))
    d = r - m
    return np.interp(grid - 1, d, r) + np.maximum(grid - 1 - d[-1], 0)


def curve(model, source, capacity, *, redshift, box_len, periods=8):
    """Use the parent off the calibrated geometries and bracketed support."""
    parent = model.copy()
    local = parent.pop("tail", None)
    geometry = {"redshift": redshift, "box_len": box_len, "periods": periods}
    key = base._geometry_key(len(capacity), box_len, redshift, periods)
    if local is None or key not in local["heads"]:
        return base.curve(parent, source, capacity, **geometry)
    if local.get("schema") != SCHEMA:
        raise ValueError("Unsupported tail inventory")
    prior = parent.pop("conditional")
    xs, ys, energy = base.curve(parent, source, capacity, **geometry)
    if not energy:
        return xs, ys, energy
    head = local["heads"][key]
    s, c = base._fields(source, capacity)
    profile = _profile(s, c, [prior["field"], local["field"]], (redshift, box_len, periods))
    products = np.asarray(head["profiles"]) * (profile - head["mean"])
    index = np.asarray(head["index"])
    lo, hi = head["support"]
    extra = np.linspace(lo, hi, 1 + round((hi - lo) / 0.00025))
    grid = np.union1d(xs, extra[~np.isin(extra.round(14), xs.round(14))])
    inside = (grid >= lo - 1e-14) & (grid <= hi + 1e-14)
    reserve = np.interp(grid, xs, ys)
    reserve[inside] = np.mean(
        [_predict(m, grid[inside], products, index) for m in head["members"]], axis=0
    )
    limit = model["completed_energy_per_H"].get(key)
    if limit is not None:
        reserve = np.minimum(reserve, np.maximum(limit - 1, grid - 1))
    reserve = np.maximum.accumulate(np.clip(reserve, 0, grid))
    absorbed = np.maximum.accumulate(np.minimum(1, grid - reserve))
    return grid, grid - absorbed, energy
