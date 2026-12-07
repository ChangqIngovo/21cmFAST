"""Fit the signed neutral-fraction correction to native ES on one periodic mesh."""
import numpy as np
from scipy.ndimage import gaussian_filter


def _arrays(native, source, capacity):
    x, s, c = (np.asarray(v, dtype=np.float64) for v in (native, source, capacity))
    if x.ndim != 3 or s.shape != x.shape or c.shape != x.shape or not x.size:
        raise ValueError("Expected three aligned nonempty 3D grids")
    if any(not np.isfinite(a).all() for a in (x, s, c)):
        raise ValueError("Nonfinite input")
    if x.min() < 0 or x.max() > 1 or s.min() < 0 or c.min() <= 0:
        raise ValueError("Expected neutral fractions in [0,1], nonnegative sources and positive capacities")
    return x, s, c


def _features(x, source, capacity):
    """Two periodic donor environments plus local ES, source, density and global stage."""
    density = capacity / np.mean(capacity)
    load = source / capacity
    donors = np.maximum(source - capacity, 0.)
    def incoming(width):
        return gaussian_filter(donors, width, mode="wrap") / capacity

    near, far = incoming(.8), incoming(2.)
    # Dimensionless features. Feature scales and hidden weights are identical at fit and inference.
    global_load = source.sum() / capacity.sum()
    global_neutral = np.sum(x * capacity) / capacity.sum()
    features = (2. * x - 1., 2. / (1. + load) - 1., np.tanh(np.log(density)),
                2. * np.tanh(near) - 1., 2. * np.tanh(far) - 1.,
                2. * gaussian_filter(x, 1., mode="wrap") - 1.,
                2. / (1. + global_load) - 1., 2. * global_neutral - 1.)
    # The first channel describes a possible signed local change from ES. The second
    # permits either sign of correction in a cell exposed to neighbouring photon surplus.
    gates = (np.maximum(1. - load, 0.) - x, np.tanh(near + far))
    return features, gates


def _design(features, gates, index, hidden, bias):
    n = len(gates[0].ravel()[index])
    x = np.empty((n, len(features)), dtype=np.float64)
    for k, f in enumerate(features):
        x[:, k] = f.ravel()[index] if np.ndim(f) else f
    h = np.column_stack((np.ones(n), x, np.tanh(x @ hidden + bias)))
    return np.column_stack([g.ravel()[index, None] * h for g in gates])


def _draw(rng, x, y, limit):
    # Balanced discovery of rare signs/neutral cells; inverse sampling probabilities
    # restore the full grid's mean-square correction objective for every snapshot.
    delta = y.ravel() - x.ravel()
    bins = np.where(delta > 1.e-5, 2, np.where(delta < -1.e-5, 0, 1))
    bins += 3 * (y.ravel() > .9)
    groups = [idx for k in range(6) if len(idx := np.flatnonzero(bins == k))]
    chosen, weights = [], []
    for group in groups:
        n = min(len(group), limit // len(groups))
        ids = rng.choice(group, size=n, replace=False) if n < len(group) else group
        chosen.append(ids)
        weights.append(np.full(n, len(group) / (x.size * n)))
    return np.concatenate(chosen), np.concatenate(weights)


def fit(samples, *, samples_per_snapshot=16384, seed=421):
    """Fit one joint squared-error loss on teacher_xHI minus native_xHI across epochs.

    Each item supplies (native ES xHI, source, capacity, teacher xHI). One item
    contributes unit weight, independently of cell count and neutral fraction.
    The nonlinear basis is frozen before reading labels. Only the signed
    readout is fitted, with weak ridge regularization and no threshold-specific head.
    """
    if samples_per_snapshot < 6 or int(samples_per_snapshot) != samples_per_snapshot:
        raise ValueError("At least six samples per snapshot are required")
    rng = np.random.default_rng(seed)
    hidden = rng.normal(0., 1.2, size=(8, 64))
    bias = rng.normal(0., .6, size=hidden.shape[1])
    gram = rhs = shape = None
    count = 0
    for native, source, capacity, teacher in samples:
        x, s, c = _arrays(native, source, capacity)
        y = np.asarray(teacher, dtype=np.float64)
        if y.shape != x.shape or not np.isfinite(y).all() or y.min() < 0 or y.max() > 1:
            raise ValueError("Expected an aligned neutral-fraction teacher grid")
        if shape is not None and x.shape != shape:
            raise ValueError("Training geometries differ")
        shape = x.shape
        ids, w = _draw(rng, x, y, int(samples_per_snapshot))
        features, gates = _features(x, s, c)
        design = _design(features, gates, ids, hidden, bias)
        weighted = design * w[:, None]
        if gram is None:
            gram, rhs = np.zeros((design.shape[1], design.shape[1])), np.zeros(design.shape[1])
        gram += weighted.T @ design
        rhs += weighted.T @ (y.ravel()[ids] - x.ravel()[ids])
        count += 1
    if count == 0:
        raise ValueError("No training snapshots")
    gram.flat[::len(rhs) + 1] += count * 1.e-7
    return {"schema": "native-es-signed-correction-1", "shape": list(shape), "snapshots": count,
            "hidden": hidden.tolist(), "bias": bias.tolist(), "readout": np.linalg.solve(gram, rhs).tolist()}


def predict_raw(model, native_xhi, source, capacity):
    """Add the inferred signed correction to ES, clipped to the [0,1] field range."""
    x, s, c = _arrays(native_xhi, source, capacity)
    if model.get("schema") != "native-es-signed-correction-1" or list(x.shape) != model["shape"]:
        raise ValueError("Model schema or grid geometry differs from training")
    features, gates = _features(x, s, c)
    hidden, bias, beta = (np.asarray(model[k]) for k in ("hidden", "bias", "readout"))
    # Block inference bounds the temporary matrix size on 128³ and larger grids.
    out = x.copy()
    for start in range(0, x.size, 16384):
        ix = slice(start, start + 16384)
        out.flat[ix] += _design(features, gates, ix, hidden, bias) @ beta
    return np.clip(out, 0., 1., out=out)


def project_mass(raw, capacity, target_mass, *, upper=None):
    """Enforce a capacity-weighted mean xHI and physical upper bounds.

    When adding neutral atoms, use the existing positive support first. On a
    fixed support, the solution is a common additive offset with box bounds.
    """
    raw, cap = np.asarray(raw, dtype=np.float64), np.asarray(capacity, dtype=np.float64)
    limit = np.ones_like(raw) if upper is None else np.asarray(upper, dtype=np.float64)
    if not raw.size or raw.shape != cap.shape or limit.shape != raw.shape:
        raise ValueError("Expected aligned nonempty raw, capacity and upper fields")
    if any(not np.isfinite(a).all() for a in (raw, cap, limit)) or cap.min() < 0:
        raise ValueError("Nonfinite field or negative capacity")
    total = cap.sum()
    if total <= 0 or limit.min() < 0 or limit.max() > 1:
        raise ValueError("Expected positive total capacity and upper bounds in [0,1]")
    target = float(target_mass)
    tol = 8. * np.finfo(float).eps
    if not np.isfinite(target) or target < 0 or target > 1:
        raise ValueError("Target must be a finite mean neutral fraction in [0,1]")
    mass = target * total
    maximum = np.sum(cap * limit)
    if (maximum == 0. and target > 0.) or mass > maximum + tol * total:
        raise ValueError("Neutral budget exceeds the available local upper bounds")
    if target == 0:
        return np.zeros_like(raw)
    if mass >= maximum:
        return limit.copy()
    field = np.clip(raw, 0., limit)
    current = np.sum(cap * field)
    if current == mass:
        return field
    support = (field > 0.) & (cap > 0.)
    if current < mass:
        positive_max = np.sum(cap[support] * limit[support])
        if mass >= positive_max:
            field[support] = limit[support]
            if mass > positive_max:
                field[~support] = limit[~support] * ((mass - positive_max) / (maximum - positive_max))
            return field
    s, w, hi = field[support], cap[support], limit[support]
    if current > mass:
        # Center on the highest neutral fraction so a tiny target remains
        # representable even when the original scores were of order unity.
        highest = np.max(s)
        s = s - highest
        lo_offset, hi_offset = 0., highest
        offset = min(highest, mass / np.sum(w[s == 0.]))
    else:
        lo_offset, hi_offset, offset = 0., 1., 0.
    # Safeguarded Newton step: the derivative is the capacity of unsaturated cells.
    for _ in range(80):
        shifted = s + offset
        value = np.clip(shifted, 0., hi)
        error = np.sum(w * value) - mass
        if abs(error) <= tol * max(mass, np.finfo(float).tiny):
            break
        if error > 0:
            hi_offset = offset
        else:
            lo_offset = offset
        slope = np.sum(w[(shifted > 0.) & (shifted < hi)])
        update = offset - error / slope if slope > 0 else np.inf
        offset = update if lo_offset < update < hi_offset else .5 * (lo_offset + hi_offset)
    field[support] = value
    return field


def predict(model, native_xhi, source, capacity, target_mass, *, upper=None):
    """Apply the learned correction with a deployable external neutral budget."""
    return project_mass(predict_raw(model, native_xhi, source, capacity),
                        capacity, target_mass, upper=upper)
