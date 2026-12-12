"""Condition neutral hydrogen survival near overlap on a frozen spatial predictor."""

from collections import defaultdict
from hashlib import sha256

import numpy as np
from scipy.spatial.distance import cdist

from . import island_distilled_field as spatial
from . import island_learned_inventory as base

SCHEMA = "native-conditional-inventory-v1"
_MIN = 0.80
_MAX = 1.032
_PROBE = 1.018
_BLEND_START = 0.94
_MIN_SEEDS = 5


def _probe(field, source, capacity, **geometry):
    """Measure mean, peak and upper-percentile hydrogen at a fixed source normalization."""
    s, c = base._fields(source, capacity)
    neutral = spatial.predict(field, s * (_PROBE * c.sum() / s.sum()), c, **geometry)
    b = neutral * (c / c.mean())
    k = max(1, int(b.size * 0.01))
    return np.log10(
        np.maximum([b.mean(), b.max(), np.partition(b.ravel(), -k)[-k]], 1e-16)
    )


def _width(energy, tail):
    """Invert the softplus without raising the physical tail to the ledger floor."""
    delta = np.abs(energy - 1.0)
    lo = np.zeros_like(delta)
    hi = np.full_like(delta, 2.0)
    for _ in range(56):
        mid = (lo + hi) / 2
        below = mid * np.logaddexp(0.0, -delta / mid) < np.maximum(tail, 1e-16)
        lo, hi = np.where(below, mid, lo), np.where(below, hi, mid)
    return (lo + hi) / 2


def _design(energy, doses, probe, centre, scale):
    return np.column_stack(
        (
            np.arcsinh((energy - 1) / 0.015) / 0.3,
            doses / 32 - 1,
            (probe - centre) / scale,
        )
    )


def _head(rows):
    energy, doses, tail, *shape = np.asarray(rows, dtype=float).T
    shape = np.stack(shape, axis=1)
    centre = shape.mean(axis=0)
    scale = np.maximum(shape.std(axis=0), 0.02) * np.sqrt(shape.shape[1]) / 0.8
    x = _design(energy, doses, shape, centre, scale)
    y = np.log(_width(energy, tail))
    intercept = float(np.median(y))
    kernel = np.exp(-0.5 * cdist(x, x, metric="sqeuclidean"))
    kernel.flat[:: len(x) + 1] += 0.04
    weights = np.linalg.solve(kernel, y - intercept)
    return {
        "centre": centre.tolist(),
        "scale": scale.tolist(),
        "centres": x.tolist(),
        "weights": weights.tolist(),
        "intercept": intercept,
        "bounds": [float(y.min()), float(y.max())],
    }


def _fit_group(records, profiles, field_model, directions):
    probes = {}
    values = []
    for signature, e, dose, tail in records:
        if signature not in probes:
            s, c, geometry = profiles[signature]
            probes[signature] = _probe(field_model, s, c, **geometry)
        values.append([e, dose, tail, *probes[signature]])
    head = _head(values)
    if directions is not None:
        head["directions"] = directions
        # Extend only over the full-dose calibration range of this order.
        head["start"] = max(_MIN, min(e for _, e, d, _ in records if d == 32))
    return head


def _validate_order(directions):
    if type(directions) is not int or directions < 1:
        raise ValueError("Expected a positive angular order")


def fit(samples, *, training_seeds, field_model=None, directions=None):
    """Fit a local correction only on geometries sampled on both sides of E/H=1.

    Inputs and labels follow island_learned_inventory.fit. The frozen field's
    training seeds must also be included in the declared training split.
    When directions is supplied, only labels at this angular order train the
    conditional correction. All rows still inform the pooled inventory.
    """
    if directions is not None:
        _validate_order(directions)
    if field_model is None:
        return base.fit(samples, training_seeds=training_seeds)
    if field_model.get("schema") != spatial.SCHEMA:
        raise ValueError("Expected a frozen distilled field")
    seeds = set(map(int, training_seeds))
    if not set(field_model["training_seeds"]) <= seeds:
        raise ValueError("Field includes seeds outside training_seeds")
    if len(seeds) < _MIN_SEEDS:
        return base.fit(samples, training_seeds=seeds)
    profiles = {}
    groups = defaultdict(list)
    support = defaultdict(lambda: (set(), set()))

    def collect():
        for row in samples:
            yield row  # Base fitting validates the ledger and training split.
            if directions is not None and row.get("directions") != directions:
                continue
            if "xhi" not in row:
                continue
            s, c = base._fields(row["s"], row["c"])
            e = float(s.sum(dtype=np.longdouble) / c.sum(dtype=np.longdouble))
            if not _MIN <= e <= _MAX:
                continue
            key = base._geometry_key(
                len(c), row["box_len"], row["redshift"], row["periods"]
            )
            dose = int(row.get("doses", 32))
            # For E>1 the escaped plus pending budget is dominated by global
            # excess. Use the actual neutral cells to preserve the small residual.
            tail = float(row["unabsorbed_per_H"])
            complete = False
            if e >= 1:
                complete = base._complete_label(row)
                tail = float(np.average(row["xhi"], weights=c))
                if abs(tail + e - 1 - row["unabsorbed_per_H"]) > 1e-8:
                    raise ValueError("Neutral mass disagrees with the training ledger")
            if dose == 32 and not complete:
                support[key][int(e >= 1)].add(int(row["seed"]))
            # Prefixes have the same normalized source. Keep only one copy of
            # each pair of fields and evaluate its probe once support is known.
            digest = sha256(np.round(s / s.mean(), 10).tobytes())
            digest.update(c.tobytes())
            signature = key, digest.digest()
            if signature not in profiles:
                geometry = {k: row[k] for k in ("redshift", "box_len", "periods")}
                profiles[signature] = s.copy(), c.copy(), geometry
            groups[key].append((signature, e, dose, tail))

    model = base.fit(collect(), training_seeds=seeds)
    heads = {}
    for key, records in groups.items():
        if min(map(len, support[key])) < _MIN_SEEDS:
            continue
        heads[key] = _fit_group(records, profiles, field_model, directions)
    if heads:
        model["conditional"] = {"schema": SCHEMA, "field": field_model, "heads": heads}
    return model


def curve(model, source, capacity, *, redshift, box_len, periods=8):
    """Construct a reusable nondecreasing 1-Lipschitz photon reserve curve."""
    geometry = {"redshift": redshift, "box_len": box_len, "periods": periods}
    pooled = model.copy()
    local = pooled.pop("conditional", None)
    xs, ys, energy = base.curve(pooled, source, capacity, **geometry)
    if local is None or energy == 0:
        return xs, ys, energy
    if local["schema"] != SCHEMA:
        raise ValueError("Unsupported conditional inventory")
    key = base._geometry_key(len(capacity), box_len, redshift, periods)
    if key not in local["heads"]:
        return xs, ys, energy
    head = local["heads"][key]
    probe = _probe(local["field"], source, capacity, **geometry)
    # Use the native knots when a dense-grid point differs only by a ULP.
    start = head.get("start", _BLEND_START)
    extra = np.linspace(start, _MAX, 1 + round((_MAX - start) / 0.0005))
    grid = np.union1d(xs, extra[~np.isin(extra.round(14), xs.round(14))])
    select = (grid >= start) & (grid <= _MAX)
    x = grid[select]
    design = _design(
        x,
        np.full_like(x, 32),
        np.broadcast_to(probe, (len(x), len(probe))),
        head["centre"],
        head["scale"],
    )
    kernel = np.exp(-0.5 * cdist(design, head["centres"], metric="sqeuclidean"))
    width = np.exp(
        np.clip(kernel @ head["weights"] + head["intercept"], *head["bounds"])
    )
    corrected = np.maximum(x - 1, 0) + width * np.logaddexp(0.0, -abs(x - 1) / width)
    reserve = np.interp(grid, xs, ys)
    blend = np.clip(np.minimum((x - start) / 0.03, (_MAX - x) / 0.008), 0, 1)
    reserve[select] = (1 - blend) * reserve[select] + blend * corrected
    limit = model["completed_energy_per_H"].get(key)
    if limit is not None:
        reserve = np.minimum(reserve, np.maximum(limit - 1, grid - 1))
    reserve = np.maximum.accumulate(np.clip(reserve, 0, grid))
    absorb = np.maximum.accumulate(np.minimum(1.0, grid - reserve))
    return grid, grid - absorb, energy
