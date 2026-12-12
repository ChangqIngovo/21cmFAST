"""Learn a full-dose reserve curve from the geometry of competing absorbers.

Each probe uses a fixed source normalization, independent of the requested
photon yield. One common neutral mass at the 0.97 probe isolates the spatial
arrangement of sources and neutral targets from abundance. The scalar fit
uses both a compact distribution of local deficits and a diffuse tail.
"""

from collections import defaultdict
from hashlib import sha256

import numpy as np

from . import island_conditional_inventory as conditional
from . import island_distilled_field as cnn
from . import island_learned_inventory as base
from . import island_survival_inventory as survival
from .island_front_model import _capped_odds

SCHEMA = "native-neutral-competition-v1"
_PROBES = (0.94, 1.018, 0.97, 0.99)
_PROBE_MASS = 0.033
_DIFFUSE_WEIGHT = 0.05


def _neighbours(a):
    return sum(np.roll(a, step, axis) for axis in range(3) for step in (-1, 1)) / 6


def _competition(logits, upper, source, density):
    """Summarize co-location, adjacent supply and exposed neutral faces."""
    x = _capped_odds(logits, upper, density, _PROBE_MASS)
    # Continuous occupancy saturates in the opaque core. These aggregates
    # require only periodic nearest-neighbour averages, even for deep shadows.
    cover = -np.expm1(-30 * x * density)
    nearby = _neighbours(source)
    exposed = cover * (1 - _neighbours(cover))
    return [
        np.mean(cover * source),
        np.mean(cover * density),
        np.mean(cover * nearby),
        np.mean(cover * _neighbours(density)),
        np.mean(exposed * nearby),
    ]


def _profile(s, c, fields, geometry):
    source, density = s / s.mean(), c / c.mean()
    params = [[np.asarray(w, dtype=np.float32) for w in f["weights"]] for f in fields]
    broad, fine, competition = [], [], []
    for probe in _PROBES:
        features, upper = cnn._native(source * probe, density, *geometry)
        for weights in params:
            logits = cnn._forward(features, weights).astype(np.float64)
            group = broad if probe in _PROBES[:2] else fine
            group.extend(survival._moments(logits, upper, density))
            if probe == 0.97:
                competition.extend(_competition(logits, upper, source, density))
    broad.extend(survival._source_bias(s, c))
    return np.asarray(broad + fine + competition)


def _scale(profiles):
    # Match the weighting of the product head for its original 64 features.
    # Allocate 2:1:2 total variance to broad, fine and competition profiles.
    broad = np.ones(64)
    for start in (28, 42):
        broad[start + 8 : start + 11] = 4
        broad[start + 13] = 4
    weights = np.concatenate(
        [
            broad * (np.sqrt(2) / np.linalg.norm(broad)),
            np.full(56, 1 / np.sqrt(56)),
            np.full(10, np.sqrt(2 / 10)),
        ]
    )
    return np.maximum(profiles.std(axis=0), 1e-6) * np.sqrt(5) / (0.45 * weights)


def _compact_tail(d, w):
    """Mean positive excess over d for a symmetric triangular law on [-w, w]."""
    return np.maximum(w - d, 0) ** 3 / (6 * w**2)


def _labels(energy, tail):
    # The small ledger entry is R below the transition and M above it.
    # Their difference, R - M = E - 1, specifies the larger entry exactly.
    d = np.abs(energy - 1)
    t = np.maximum(tail, 1e-16)
    lo = d.copy()
    hi = d + 6 * t + 2 * d
    for _ in range(56):
        mid = (lo + hi) / 2
        small = _compact_tail(d, mid) < t
        lo, hi = np.where(small, mid, lo), np.where(small, hi, mid)
    return np.column_stack([np.sqrt((lo + hi) / 2), 2 * np.sqrt(t * (d + t))])


def _tails(energy, labels):
    d = np.abs(energy - 1)
    root, z = labels.T
    compact = _compact_tail(d, root**2)
    # Rationalization retains a positive diffuse tail as the compact
    # population runs out of absorbers. Only an independent completion
    # bound or rounding at the ledger limit can saturate the inventory.
    diffuse = 0.5 * z**2 / (np.hypot(z, d) + d)
    return (1 - _DIFFUSE_WEIGHT) * compact + _DIFFUSE_WEIGHT * diffuse


def _fit_group(rows, fields, directions):
    examples = []
    for s, c, geometry, observations in rows:
        shape = _profile(s, c, fields, geometry)
        examples.extend([e, t, *shape] for e, t in observations)
    samples = np.asarray(examples)
    energy, tail = samples[:, :2].T
    shape = samples[:, 2:]
    mean, scale = shape.mean(axis=0), _scale(shape)
    p = (shape - mean) / scale
    labels = _labels(energy, tail)
    intercept = labels.mean(axis=0)
    k = survival._product_kernel(energy, energy, p @ p.T)
    k.flat[:: len(k) + 1] += 0.03
    alpha = np.linalg.solve(k, labels - intercept)
    return {
        "directions": directions,
        "mean": mean.tolist(),
        "scale": scale.tolist(),
        "centres": p.tolist(),
        "energies": energy.tolist(),
        "weights": alpha.tolist(),
        "intercept": intercept.tolist(),
        "bounds": [labels.min(axis=0).tolist(), labels.max(axis=0).tolist()],
        "support": [float(energy.min()), float(energy.max())],
    }


def fit(
    inventory_model, samples, *, training_seeds, field_model=None, directions=1536,
    _head_builder=None,
):
    """Fit independently bracketed coevals from full-dose training ledgers."""
    conditional._validate_order(directions)
    allowed = set(map(int, training_seeds))
    used = set(inventory_model["training_seeds"])
    if not used <= allowed:
        raise ValueError("Inventory outside training_seeds")
    prior = inventory_model.get("conditional")
    if prior is None or field_model is None:
        return inventory_model
    if prior.get("schema") != conditional.SCHEMA or any(
        key in inventory_model for key in ("survival", "competition", "crossfit")
    ):
        raise ValueError("Expected the original conditional checkpoint")
    fields = [prior["field"], field_model]
    for field in fields:
        if (
            field.get("schema") != cnn.SCHEMA
            or not set(field["training_seeds"]) <= allowed
        ):
            raise ValueError("Expected a CNN fitted only on training_seeds")
        used.update(field["training_seeds"])
    groups = defaultdict(dict)
    coverage = defaultdict(lambda: (set(), set()))
    for row in samples:
        seed = int(row["seed"])
        if seed not in allowed:
            raise ValueError("Sample outside training_seeds")
        if row.get("directions") != directions or row.get("doses", 32) != 32:
            continue
        geometry = row["redshift"], row["box_len"], row["periods"]
        key = base._geometry_key(len(row["c"]), geometry[1], geometry[0], geometry[2])
        if prior["heads"].get(key, {}).get("directions") != directions:
            continue
        s, c = base._fields(row["s"], row["c"])
        e = float(s.sum(dtype=np.longdouble) / c.sum(dtype=np.longdouble))
        lo, hi = conditional._MIN, conditional._MAX
        if not lo - 8 * np.spacing(lo) <= e <= hi + 8 * np.spacing(hi):
            continue
        tail, complete = survival._observation(row, e, c)
        if not complete:
            limit = inventory_model["completed_energy_per_H"].get(key)
            if limit is not None and e >= limit:
                raise ValueError("Resolved training tail contradicts prior completion")
            coverage[key][int(e >= 1)].add(seed)
        used.add(seed)
        digest = sha256(np.round(s / s.mean(), 10).tobytes())
        digest.update(c.tobytes())
        name = digest.digest()
        if name not in groups[key]:
            groups[key][name] = s.copy(), c.copy(), geometry, []
        groups[key][name][-1].append((e, tail))
    build = _fit_group if _head_builder is None else _head_builder
    heads = {
        key: build(group.values(), fields, directions)
        for key, group in groups.items()
        if min(map(len, coverage[key])) >= conditional._MIN_SEEDS
    }
    if not heads:
        return inventory_model
    local = {"schema": SCHEMA, "field": field_model, "heads": heads}
    return {**inventory_model, "training_seeds": sorted(used), "competition": local}


def _predict(head, x, profile):
    geometry = (profile - head["mean"]) / head["scale"]
    similarity = np.asarray(head["centres"]) @ geometry
    k = survival._product_kernel(x, np.asarray(head["energies"]), similarity)
    labels = np.clip(k @ head["weights"] + head["intercept"], *head["bounds"])
    return np.maximum(x - 1, 0) + _tails(x, labels)


def curve(model, source, capacity, *, redshift, box_len, periods=8):
    """Project the common source-rescaling curve onto the ordered photon ledger."""
    parent = model.copy()
    local = parent.pop("competition", None)
    geometry = {"redshift": redshift, "box_len": box_len, "periods": periods}
    key = base._geometry_key(len(capacity), box_len, redshift, periods)
    if local is None or key not in local["heads"]:
        return base.curve(parent, source, capacity, **geometry)
    if local.get("schema") != SCHEMA:
        raise ValueError("Unsupported competition inventory")
    prior = parent.pop("conditional")
    xs, ys, energy = base.curve(parent, source, capacity, **geometry)
    if not energy:
        return xs, ys, energy
    head = local["heads"][key]
    s, c = base._fields(source, capacity)
    shape = _profile(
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
