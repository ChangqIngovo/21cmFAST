"""Calibrate the late neutral mass before assigning photons to individual cells."""

import numpy as np


def _counts(inputs):
    atoms = np.sum(inputs["capacity"], dtype=np.longdouble)
    emitted = np.sum(inputs["source"], dtype=np.longdouble)
    if not np.isfinite(atoms + emitted) or atoms <= 0 or emitted < 0:
        raise ValueError("Invalid total number of atoms or photons")
    return atoms, emitted


def _mass(field, capacity, atoms):
    # The product must use at least double precision for native float32 grids.
    return float(np.sum(np.multiply(capacity, field, dtype=np.float64),
                        dtype=np.longdouble) / atoms)


def _coordinates(inputs, anchor, atoms, emitted):
    cap = inputs["capacity"]
    q = _mass(anchor["xHI"], cap, atoms)
    floor = float(max(0, 1 - emitted / atoms))
    es = _mass(inputs["native_es_xHI"], cap, atoms)
    features = np.array([np.log(max(q - floor, 1e-12)),
                         np.log(max(es, 1e-12)), np.log1p(float(emitted / atoms))])
    return q, floor, features


def sample(seed, z, inputs, base, anchor, truth):
    atoms, emitted = _counts(inputs)
    q, floor, features = _coordinates(inputs, anchor, atoms, emitted)
    measured = _mass(truth, inputs["capacity"], atoms)
    return dict(seed=int(seed), z=float(z), q=q, floor=floor, truth=measured,
                features=features.tolist())


def _table(rows):
    x = np.asarray([r["features"] for r in rows])
    log_ratio = np.log([(r["truth"] - r["floor"]) / (r["q"] - r["floor"]) for r in rows])
    # Log-inventory and native ES inventory locate bubble overlap. Each coordinate
    # has a floor on its scale, so nearly constant load cannot dominate distances.
    scale = np.maximum(np.ptp(x, axis=0), [.8, .8, .2])
    return dict(x=x.tolist(), log_ratio=log_ratio.tolist(), scale=scale.tolist())


def _delta(table, point, width):
    if not table.get("x"):
        return 0.
    ratios = np.asarray(table["log_ratio"])
    offsets = (np.asarray(table["x"]) - point) / table["scale"]
    distances = np.sqrt(np.mean(offsets**2, axis=1))
    weights = np.exp(-.5 * (distances / width)**2)
    if weights.sum() < 1e-6:
        return 0.
    return float(np.dot(weights, ratios) / (weights.sum() + .05))


def fit(pairs):
    """Select smoothing width using only alternate training seeds, including a no-op."""
    rows = [row for row in pairs if 0 < row["q"] <= .2
            and min(row["q"], row["truth"]) > row["floor"] + 1e-10]
    seeds = sorted({r["seed"] for r in rows})
    result = dict(x=[], width=0., n=len(rows), training_seeds=seeds, cv_mean_abs_log_ratio={})
    if len(seeds) < 2:
        return result
    widths = (0., .045, .09, .18, .36)
    losses = {width: [] for width in widths}
    for seed in seeds:
        table = _table([r for r in rows if r["seed"] != seed])
        held = [r for r in rows if r["seed"] == seed]
        for width in widths:
            errors = []
            for r in held:
                actual = np.log((r["truth"] - r["floor"]) / (r["q"] - r["floor"]))
                correction = _delta(table, r["features"], width) if width else 0.
                errors.append(abs(actual - correction))
            losses[width].append(np.mean(errors))
    loss = {width: float(np.mean(scores)) for width, scores in losses.items()}
    result.update(_table(rows), width=min(widths, key=loss.get),
                  cv_mean_abs_log_ratio={str(w): v for w, v in loss.items()})
    return result


def predict(coeffs, inputs, base, anchor, redshift, box_len):
    """Return the feasible mass target and its predicted photon reserve."""
    from research.pc_analytic_emulator.late_candidate import local_bound

    atoms, emitted = _counts(inputs)
    q, floor, features = _coordinates(inputs, anchor, atoms, emitted)
    reserve = float(anchor["predicted_unabsorbed_photons"])
    if q == 0 or q <= floor or not coeffs["width"]:
        return q, reserve
    upper = local_bound(inputs["source"], inputs["capacity"], redshift, box_len)
    ceiling = _mass(upper, inputs["capacity"], atoms)
    if ceiling + 2e-13 < floor:
        raise ValueError("Local absorption and global photon counts have incompatible bounds")
    delta = _delta(coeffs, features, coeffs["width"])
    if delta == 0:
        return q, reserve
    target = float(np.clip(floor + (q - floor) * np.exp(delta), floor, ceiling))
    absorbed = np.clip(atoms * (1 - np.longdouble(target)), 0, min(atoms, emitted))
    return target, float(emitted - absorbed)
