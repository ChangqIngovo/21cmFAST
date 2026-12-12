"""Estimate hydrogen survival from two fixed exposures of frozen spatial models.

The probes are independent of the requested source amplitude. They summarize
the spread of both the front and the last neutral pockets. The dependence on
source placement varies smoothly with photon yield. Only full-dose labels
train this width law, avoiding confusion with a shorter pulse sequence.
"""

from collections import defaultdict
from hashlib import sha256

import numpy as np
from scipy.special import expit

from . import island_conditional_inventory as conditional
from . import island_distilled_field as cnn
from . import island_learned_inventory as base

SCHEMA = "native-neutral-survival-v2"
ALGEBRAIC_SCHEMA = "native-neutral-survival-product-v1"
_PROBES = (0.94, 1.018)


def _moments(logits, upper, density):
    x = upper * expit(logits)
    b = x * density
    # Occupancy of the highest-ranked 1%, 2%, 4%, 10% and 20% of cells.
    counts = np.maximum(
        1, np.rint(np.array([1, 2, 4, 10, 20]) * b.size / 100).astype(int)
    )
    peaks = np.partition(b.ravel(), -counts)[-counts]
    scales = [
        b.mean(),
        b.max(),
        *peaks,
        np.mean(b * b) / max(b.mean(), 1e-20),
        x.mean(),
        x.max(),
        x.std(),
    ]
    moments = np.log10(np.maximum(scales, 1e-20))
    # Keep logits in log space even where the unconstrained field saturates.
    return [*moments, logits.mean(), np.sqrt(np.mean(logits**2)), logits.max()]


def _source_bias(s, c):
    """Measure source clustering from the grids without supplying an arm label."""
    unit, density = s / s.mean(), c / c.mean()
    u, v = np.log(density), np.log(np.maximum(unit, 1e-12))

    def slope(a, b):
        return np.mean((a - a.mean()) * (b - b.mean())) / max(a.var(), 1e-10)

    # Weak emitters trace the low-flux environment around surviving islands.
    # The slope uses log density as the independent variable. Both components
    # are continuous inputs to the regression, even in intermediate cases.
    low = unit <= np.median(unit)
    middle = unit <= np.quantile(unit, 0.8)
    product = unit * density
    return [
        slope(u, v),
        np.mean((u - u.mean()) * (v - v.mean())) / max(u.std() * v.std(), 1e-10),
        v.std(),
        product.mean(),
        slope(u[low], v[low]),
        v[low].std(),
        product[low].mean(),
        product[middle].mean(),
    ]


def _profile(s, c, fields, geometry):
    density = c / c.mean()
    unit = s * (c.sum() / s.sum())
    weights = [[np.asarray(w, dtype=np.float32) for w in f["weights"]] for f in fields]
    columns = []
    for probe in _PROBES:
        features, upper = cnn._native(unit * probe, c, *geometry)
        for params in weights:
            logits = cnn._forward(features, params).astype(np.float64)
            columns.extend(_moments(logits, upper, density))
    return columns + _source_bias(s, c)


def _energy_kernel(x, y):
    return np.exp(-0.5 * ((x[:, None] - y) / 0.02) ** 2)


def _product_kernel(x, y, similarity):
    """Let the mean change faster with yield than the profile coefficients."""
    d2 = (x[:, None] - y) ** 2
    return np.exp(-0.5 * d2 / 0.015**2) + np.exp(-0.5 * d2 / 0.05**2) * similarity


def _product_scale(profiles):
    # Each of the two exposures has two 14-moment CNN summaries. Give the
    # late xHI mean, peak and dispersion and the largest logit greater weight.
    weights = np.ones(profiles.shape[1])
    for start in (28, 42):
        weights[start + 8 : start + 11] = 4
        weights[start + 13] = 4
    spread = np.maximum(profiles.std(axis=0), 1e-5)
    return spread * np.linalg.norm(weights) / (0.3 * weights)


def _fit_group(rows, fields, directions, *, algebraic=False):
    examples = []
    for s, c, geometry, observations in rows:
        shape = _profile(s, c, fields, geometry)
        examples.extend([e, t, *shape] for e, t in observations)
    energy, tail, *columns = np.asarray(examples, dtype=np.float64).T
    profiles = np.stack(columns, axis=1)
    mean = profiles.mean(axis=0)
    if algebraic:
        scale = _product_scale(profiles)
        p = (profiles - mean) / scale
        # R - M = E - 1. Either side of the transition, min(M, R)
        # and the excess give the symmetric target 2 sqrt(M R).
        t = np.maximum(tail, 1e-16)
        labels = 2 * np.sqrt(t * (t + np.abs(energy - 1)))
        k = _product_kernel(energy, energy, p @ p.T)
    else:
        scale = np.maximum(profiles.std(axis=0), 1e-5) * np.sqrt(len(mean)) / 0.35
        p = (profiles - mean) / scale
        labels = conditional._width(energy, tail)
        k = _energy_kernel(energy, energy) * (1 + p @ p.T)
    offset = float(labels.mean())
    k.flat[:: len(k) + 1] += 0.03
    alpha = np.linalg.solve(k, labels - offset)
    return {
        "directions": directions,
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "energies": energy.tolist(),
        "centres": p.tolist(),
        "weights": alpha.tolist(),
        "intercept": offset,
        "bounds": [float(labels.min()), float(labels.max())],
        "support": [float(energy.min()), float(energy.max())],
    }


def _observation(row, energy, c):
    reserve = float(row["unabsorbed_per_H"])
    complete = base._complete_label(row)
    neutral = float(np.average(row["xhi"], weights=c))
    if not (
        np.isfinite(reserve)
        and 0 <= reserve <= energy + 1e-8
        and abs(neutral + energy - 1 - reserve) <= 1e-8
    ):
        raise ValueError("Neutral survival training labels disagree with the ledger")
    # Avoid subtracting the large excess from the tiny neutral tail.
    return (neutral if energy >= 1 else reserve), complete


def fit(
    inventory_model,
    samples,
    *,
    training_seeds,
    field_model=None,
    directions=1536,
    algebraic=False,
):
    """Upgrade an existing conditional checkpoint using only its calibrated order.

    The split must contain the training seeds of both spatial models and the
    input inventory. Keep the original coefficients for unbracketed coevals.
    With algebraic=True, regress twice the geometric mean of the reserve
    and the neutral mass fraction. The default preserves the softplus law.
    """
    conditional._validate_order(directions)
    permitted = set(map(int, training_seeds))
    if not set(inventory_model["training_seeds"]) <= permitted:
        raise ValueError("Inventory includes seeds outside training_seeds")
    prior = inventory_model.get("conditional")
    if prior is None or field_model is None:
        return inventory_model
    if "survival" in inventory_model or prior.get("schema") != conditional.SCHEMA:
        raise ValueError("Expected the original conditional checkpoint")
    fields = [prior["field"], field_model]
    for field in fields:
        if (
            field.get("schema") != cnn.SCHEMA
            or not set(field["training_seeds"]) <= permitted
        ):
            raise ValueError("Expected a CNN fitted only on training_seeds")
    groups = defaultdict(dict)
    coverage = defaultdict(lambda: (set(), set()))
    used = set(inventory_model["training_seeds"]).union(
        *(field["training_seeds"] for field in fields)
    )
    for row in samples:
        seed = int(row["seed"])
        if seed not in permitted:
            raise ValueError("Sample outside training_seeds")
        if row.get("directions") != directions or row.get("doses", 32) != 32:
            continue
        geometry = row["redshift"], row["box_len"], row["periods"]
        key = base._geometry_key(len(row["c"]), geometry[1], geometry[0], geometry[2])
        head = prior["heads"].get(key)
        if head is None or head.get("directions") != directions:
            continue
        s, c = base._fields(row["s"], row["c"])
        energy = float(s.sum(dtype=np.longdouble) / c.sum(dtype=np.longdouble))
        # Native arrays are normalized before storage. Summing them can move
        # a nominal endpoint a few ULPs across a calibration boundary.
        lo, hi = conditional._MIN, conditional._MAX
        if not lo - 8 * np.spacing(lo) <= energy <= hi + 8 * np.spacing(hi):
            continue
        tail, complete = _observation(row, energy, c)
        if not complete:
            limit = inventory_model["completed_energy_per_H"].get(key)
            if limit is not None and energy >= limit:
                raise ValueError("Resolved training tail contradicts prior completion")
            coverage[key][int(energy >= 1)].add(seed)
        used.add(seed)
        # Deduplicate source rescalings before either CNN runs.
        digest = sha256(np.round(s / s.mean(), 10).tobytes())
        digest.update(c.tobytes())
        name = digest.digest()
        if name not in groups[key]:
            groups[key][name] = s.copy(), c.copy(), geometry, []
        groups[key][name][-1].append((energy, tail))
    heads = {}
    for key, records in groups.items():
        if min(map(len, coverage[key])) >= conditional._MIN_SEEDS:
            heads[key] = _fit_group(
                records.values(), fields, directions, algebraic=algebraic
            )
    if not heads:
        return inventory_model
    schema = ALGEBRAIC_SCHEMA if algebraic else SCHEMA
    local = {"schema": schema, "field": field_model, "heads": heads}
    return {**inventory_model, "training_seeds": sorted(used), "survival": local}


def _predict(head, x, profile, *, algebraic=False):
    geometrical = (np.asarray(profile) - head["mean"]) / head["scale"]
    centres = np.asarray(head["centres"])
    energies = np.asarray(head["energies"])
    if algebraic:
        k = _product_kernel(x, energies, centres @ geometrical)
        z = np.clip(k @ head["weights"] + head["intercept"], *head["bounds"])
        d = np.abs(x - 1)
        # Rationalize the smaller root to retain tiny positive tails.
        tail = 0.5 * z * z / (np.hypot(z, d) + d)
        return np.maximum(x - 1, 0) + tail
    k = _energy_kernel(x, energies) * (1 + centres @ geometrical)
    width = np.clip(k @ head["weights"] + head["intercept"], *head["bounds"])
    return np.maximum(x - 1, 0) + width * np.logaddexp(0, -np.abs(x - 1) / width)


def curve(model, source, capacity, *, redshift, box_len, periods=8):
    """Build one ordered reserve curve shared by all amplitudes of this coeval."""
    old = model.copy()
    local = old.pop("survival", None)
    geometry = {"redshift": redshift, "box_len": box_len, "periods": periods}
    key = base._geometry_key(len(capacity), box_len, redshift, periods)
    if local is None or key not in local["heads"]:
        return base.curve(old, source, capacity, **geometry)
    if local.get("schema") not in (SCHEMA, ALGEBRAIC_SCHEMA):
        raise ValueError("Unsupported survival inventory")
    prior = old.pop("conditional")
    xs, ys, energy = base.curve(old, source, capacity, **geometry)
    if not energy:
        return xs, ys, energy
    s, c = base._fields(source, capacity)
    head = local["heads"][key]
    profile = _profile(
        s, c, [prior["field"], local["field"]], (redshift, box_len, periods)
    )
    lo, hi = head["support"]
    extra = np.linspace(lo, hi, 1 + round((hi - lo) / 0.00025))
    grid = np.union1d(xs, extra[~np.isin(extra.round(14), xs.round(14))])
    inside = (grid >= lo - 1e-14) & (grid <= hi + 1e-14)
    reserve = np.interp(grid, xs, ys)
    reserve[inside] = _predict(
        head, grid[inside], profile, algebraic=local["schema"] == ALGEBRAIC_SCHEMA
    )
    limit = model["completed_energy_per_H"].get(key)
    if limit is not None:
        reserve = np.minimum(reserve, np.maximum(limit - 1, grid - 1))
    # Both unabsorbed and absorbed photons must increase with emitted yield.
    reserve = np.maximum.accumulate(np.clip(reserve, 0, grid))
    absorbed = np.maximum.accumulate(np.minimum(1.0, grid - reserve))
    return grid, grid - absorbed, energy
