"""Stage-dependent neutral-island reconstruction on a periodic mesh.

The ordinal head orders cells by their surviving fraction of locally available
neutral hydrogen. The training cubes independently supply the amount of
available capacity occupied by each quantile of surviving neutral atoms.
Inference transports its own predicted inventory through this learned profile.
"""
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter

from research.pc_analytic_emulator.late_candidate import local_bound
from research.pc_analytic_emulator.late_validation import BANDS, _spectra
if __package__:
    from . import inventory
else:
    import inventory


_THRESHOLDS = np.array([1.e-5, .05, .25, .5, .75, .90, .98], dtype=np.float32)
_QUANTILES = np.unique(np.r_[np.linspace(0., .99, 199), np.linspace(.99, .9999, 21), 1.])
_VARIANTS = ("ordinal", "anchor_rank")


def _stage(q):
    # The frozen wavelet model is outside its smooth blending region here.
    t = float(np.clip((.15 - q) / .05, 0., 1.))
    return t * t * (3. - 2. * t)


def _mean(neutral, cap):
    return float(np.sum(np.multiply(neutral, cap, dtype=np.float64), dtype=np.float64) / np.sum(cap, dtype=np.float64))


def _relative(neutral, upper):
    return np.clip(np.divide(neutral, upper, out=np.zeros_like(upper, dtype="f8"),
                             where=upper > 0), 0., 1.)


def _columns(inputs, base, anchor, upper, q, box):
    cap = inputs["capacity"]
    d = np.asarray(cap / cap.mean(dtype=np.float64), dtype=np.float32)
    load = np.asarray(inputs["source"] / cap, dtype=np.float32)
    es, frozen, prior = [np.asarray(a, dtype=np.float32) for a in
                         (inputs["native_es_xHI"], base["xHI"], anchor["xHI"])]
    prior_frac = np.asarray(_relative(prior, upper), dtype=np.float32)
    yield from (es, frozen, prior, prior_frac, np.asarray(upper, dtype=np.float32),
                np.log(d), np.log1p(load), np.full_like(d, np.log(max(q, 1.e-12))))
    # Density-weighted native, v2 and wavelet neighbours encode island interiors
    # as well as fronts. Radii use comoving Mpc, all filters wrap at the edge.
    support = (frozen > 1.e-5).astype(np.float32)
    for radius in (2., 4., 12.):
        sigma = radius * len(d) / box
        def smooth(x):
            return gaussian_filter(x, sigma, mode="wrap")
        sd = smooth(d)
        yield np.log(sd)
        yield np.log1p(smooth(load * d) / sd)
        yield smooth(es * d) / sd
        yield smooth(frozen * d) / sd
        yield smooth(prior * d) / sd
        yield smooth(support)
    for a in (es, frozen, prior):
        yield maximum_filter(a, size=3, mode="wrap") - a
        yield a - minimum_filter(a, size=3, mode="wrap")


def _profile(truth, upper, density):
    # Invert the cumulative neutral-atom distribution. Its slope in capacity
    # coordinates is at least one because a cell can use at most its own bound.
    r = _relative(truth, upper).ravel()
    positive = np.flatnonzero(r > 0)
    if not len(positive):
        return None
    ids = positive[np.argsort(-r[positive], kind="stable")]
    potential = (density * upper).ravel()[ids]
    neutral = np.cumsum(potential * r[ids], dtype=np.longdouble)
    available = np.cumsum(potential, dtype=np.longdouble)
    u = np.r_[0., np.asarray(neutral / neutral[-1], dtype=np.float64)]
    v = np.r_[0., np.asarray(available / neutral[-1], dtype=np.float64)]
    curve = np.interp(_QUANTILES, u, v)
    return (_QUANTILES + np.maximum.accumulate(np.maximum(curve - _QUANTILES, 0.))).tolist()


def _training_rows(seed, z, inputs, base, anchor, truth, upper, q, box):
    # Sample disjoint strata, including false-positive fronts and dark cells.
    # Equal representation stops the rarest late cores disappearing from a batch.
    rng = np.random.default_rng([int(seed), int(round(1.e5 * z)), 7169])
    ids = []
    residual = truth > 1.e-5
    front = (base["xHI"] > 1.e-5) | (anchor["xHI"] > 1.e-5) | (inputs["native_es_xHI"] > .05)
    for mask in ((~residual) & ~front, (~residual) & front, residual & (truth <= .1),
                 (truth > .1) & (truth <= .5), (truth > .5) & (truth <= .9), truth > .9):
        pool = np.flatnonzero(mask & (upper > 1.e-8))
        if len(pool):
            ids.append(rng.choice(pool, size=min(len(pool), 480), replace=False))
    if not ids:
        return None
    take = np.concatenate(ids)
    features = np.column_stack([f.ravel()[take] for f in _columns(inputs, base, anchor, upper, q, box)])
    labels = _relative(truth.ravel()[take], upper.ravel()[take]).astype(np.float32)
    weights = np.concatenate([np.full(len(index), 1. / (len(ids) * len(index))) for index in ids])
    return features, labels, weights


def _fit_rank(examples):
    # Balance seeds, epochs within seed, and sampled strata within an epoch.
    n_epochs = {}
    for seed, _, _ in examples:
        n_epochs[seed] = n_epochs.get(seed, 0) + 1
    x = np.concatenate([row[0] for _, _, row in examples])
    y = np.concatenate([row[1] for _, _, row in examples])
    w = np.concatenate([row[2] / n_epochs[seed] for seed, _, row in examples])
    w = (w / w.mean()).astype(np.float32)
    center = np.median(x, axis=0).astype(np.float32)
    spread = np.maximum(np.std(x, axis=0, dtype=np.float64), .015).astype(np.float32)
    x = np.clip((x - center) / spread, -8., 8.)
    # The continuous output resolves amplitude within an ordinal interval.
    y = np.column_stack([y] + [(y > t).astype(np.float32) for t in _THRESHOLDS])
    rng = np.random.default_rng(91427)
    dims = (x.shape[1], 48, 32, y.shape[1])
    params = []
    for left, right in zip(dims, dims[1:]):
        params.extend([(rng.normal(size=(left, right)) * np.sqrt(2. / (left + right))).astype("f4"),
                       np.zeros(right, dtype="f4")])
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    step = 0
    for epoch in range(36):
        order = rng.permutation(len(x))
        rate = .0018 * (.18 + .82 * np.cos(.5 * np.pi * epoch / 36.) ** 2)
        for start in range(0, len(order), 384):
            ix = order[start:start + 384]
            xx = x[ix]
            w1, b1, w2, b2, w3, b3 = params
            h1 = np.tanh(xx @ w1 + b1)
            h2 = np.tanh(h1 @ w2 + b2)
            prob = 1. / (1. + np.exp(-np.clip(h2 @ w3 + b3, -30., 30.)))
            err = (prob - y[ix]) * (w[ix, None] / (len(ix) * y.shape[1]))
            d2 = (err @ w3.T) * (1. - h2 * h2)
            d1 = (d2 @ w2.T) * (1. - h1 * h1)
            grads = (xx.T @ d1, d1.sum(0), h1.T @ d2, d2.sum(0), h2.T @ err, err.sum(0))
            step += 1
            alpha = rate * np.sqrt(1. - .999 ** step) / (1. - .9 ** step)
            for j, (p, grad) in enumerate(zip(params, grads)):
                if p.ndim == 2:
                    grad = grad + 1.e-5 * p
                first[j] *= .9
                first[j] += .1 * grad
                second[j] *= .999
                second[j] += .001 * grad * grad
                p -= alpha * first[j] / (np.sqrt(second[j]) + 1.e-8)
    return {"center": center.tolist(), "spread": spread.tolist(), "layers": [p.tolist() for p in params]}


def _anchor_needs_correction(truth, prior, cap, box):
    teacher_core = truth > .9
    anchor_core = prior > .9
    n_true = np.count_nonzero(teacher_core)
    n_pred = np.count_nonzero(anchor_core)
    hits = np.count_nonzero(teacher_core & anchor_core)
    if max(n_true, n_pred) and hits < .9 * max(n_true, n_pred):
        return 1.
    band = _spectra(prior, truth, cap, box).get(BANDS[0])
    if not band or not band["defined"] or band["undefined"]:
        return 1.
    mass_ratio = _mean(truth, cap) / _mean(prior, cap)
    for shell in band["shells"]:
        error = shell["signed_error"]
        shape_error = (1. + error) * mass_ratio**2 - 1.
        if max(abs(error), abs(shape_error)) > .01:
            return 1.
    return 0.


def fit(examples, *, box_len=256.):
    """Consume (seed, z, native_inputs, frozen_v2, wavelet, teacher_xHI) once."""
    rows, profiles, budgets, correction = [], [], [], []
    seen = set()
    shape = None
    for seed, z, inputs, base, anchor, truth in examples:
        seed, z = int(seed), float(z)
        if (seed, z) in seen:
            raise ValueError("Repeated training seed and epoch")
        seen.add((seed, z))
        cap = inputs["capacity"]
        if shape is None:
            shape = cap.shape
        if len(shape) != 3 or len(set(shape)) != 1 or cap.shape != shape or truth.shape != shape:
            raise ValueError("Expected aligned training cubes on one geometry")
        budgets.append(inventory.sample(seed, z, inputs, base, anchor, truth))
        q = _mean(base["xHI"], cap)
        if not _stage(q) or not np.any(truth) or not np.any(anchor["xHI"]):
            continue
        upper = local_bound(inputs["source"], cap, z, box_len)
        curve = _profile(truth, upper, cap / np.mean(cap, dtype=np.float64))
        samples = _training_rows(seed, z, inputs, base, anchor, truth, upper, q, box_len)
        if curve is not None and samples is not None:
            profiles.append((seed, q, curve))
            correction.append((seed, q, _anchor_needs_correction(truth, anchor["xHI"], cap, box_len)))
            rows.append((seed, z, samples))
    if not rows:
        raise ValueError("Need positive, partially neutral late training snapshots")
    return {"schema": "late-island-rank-1", "dimension": shape[0], "box_len": float(box_len),
            "ordinal": _fit_rank(sorted(rows, key=lambda r: (r[0], r[1]))),
            "inventory": inventory.fit(budgets), "profiles": sorted(profiles),
            "correction_weight": sorted(correction),
            "training_snapshots": len(seen), "positive_shape_snapshots": len(rows)}


def _stage_average(profiles, q):
    # Interpolate in log neutral mass within each seed before averaging seeds.
    by_seed = {}
    for seed, stage, curve in profiles:
        by_seed.setdefault(seed, []).append((np.log(max(stage, 1.e-12)), curve))
    curves = []
    loc = np.log(max(q, 1.e-12))
    for rows in by_seed.values():
        rows.sort(key=lambda r: r[0])
        x, table = zip(*rows)
        j = int(np.searchsorted(x, loc, side="right"))
        if j == 0 or j == len(rows):
            curves.append(table[0] if j == 0 else table[-1])
        else:
            t = (loc - x[j-1]) / (x[j] - x[j-1])
            curves.append((1. - t) * np.asarray(table[j-1]) + t * np.asarray(table[j]))
    return np.mean(curves, axis=0)


def _rank(head, inputs, base, anchor, upper, q, box):
    layers = [np.array(p, dtype="f4") for p in head["layers"]]
    center, spread = [np.array(head[key], dtype="f4") for key in ("center", "spread")]
    x = np.empty((upper.size, len(center)), dtype="f4")
    for col, values in enumerate(_columns(inputs, base, anchor, upper, q, box)):
        x[:, col] = np.clip((values.ravel() - center[col]) / spread[col], -8., 8.)
    score = np.empty(upper.size, dtype="f8")
    w1, b1, w2, b2, w3, b3 = layers
    # Integration of ordinal survival probabilities estimates the expected
    # fraction. Using logits for the continuous channel distinguishes deep cores.
    edges = np.r_[0., .5 * (_THRESHOLDS[1:] + _THRESHOLDS[:-1]), 1.]
    for start in range(0, len(score), 16384):
        end = start + 16384
        h = np.tanh(np.tanh(x[start:end] @ w1 + b1) @ w2 + b2)
        logits = np.asarray(h @ w3 + b3, dtype="f8")
        ordinal = 1. / (1. + np.exp(-np.clip(logits[:, 1:], -30., 30.)))
        # Both terms increase monotonically with neutral survivability.
        score[start:end] = ordinal @ np.diff(edges) + .12 * logits[:, 0]
    return score.reshape(upper.shape)


def _transport(rank, density, upper, target, curve):
    # All tied ranks receive the same fractional filling. This keeps a flat
    # region invariant under translations even when its quota ends inside it.
    ids = np.flatnonzero(upper)
    ids = ids[np.argsort(-rank.ravel()[ids], kind="stable")]
    weights = (density * upper).ravel()[ids]
    mass = float(target * np.sum(density, dtype=np.float64))
    field = np.zeros(upper.shape, dtype="f8")
    if mass == 0:
        return field
    capacity = float(np.sum(weights, dtype=np.float64))
    if not ids.size or mass > capacity * (1 + 5.e-14):
        raise ValueError("Independent inventory exceeds local capacity")
    if mass >= capacity:
        return upper.copy()
    # If the training profile would occupy more atoms than exist in this box,
    # reduce only its unused capacity. Each interval still has filling <= 1.
    if curve[-1] > capacity / mass:
        factor = max(0., (capacity / mass - 1.) / (curve[-1] - 1.))
        curve = _QUANTILES + factor * (curve - _QUANTILES)
    values = rank.ravel()[ids]
    starts = np.r_[0, np.flatnonzero(values[1:] != values[:-1]) + 1]
    group_weight = np.add.reduceat(weights, starts)
    ends = np.asarray(np.cumsum(group_weight, dtype=np.longdouble) / mass, dtype="f8")
    edges = np.r_[0., ends]
    segments = np.searchsorted(curve, edges, side="right") - 1
    # Most cells lie wholly in a single interval. Its slope avoids subtracting
    # nearly equal CDF values millions of times on a production grid.
    slopes = np.r_[np.diff(_QUANTILES) / np.diff(curve), 0.]
    filling = slopes[segments[:-1]]
    cross = np.flatnonzero(segments[:-1] != segments[1:])
    left = np.interp(edges[cross], curve, _QUANTILES)
    right = np.interp(edges[cross + 1], curve, _QUANTILES)
    filling[cross] = (right - left) * mass / group_weight[cross]
    filling = np.clip(filling, 0., 1.)
    field.ravel()[ids] = upper.ravel()[ids] * np.repeat(filling, np.diff(np.r_[starts, len(ids)]))
    if abs(_mean(field, density) - target) > 5.e-13:
        raise FloatingPointError("Neutral rank projection missed its independent inventory")
    return field


def predict(model, inputs, base, anchor, redshift, box_len, *, variant="ordinal"):
    """Reconstruct the field from native predictors and a frozen wavelet result."""
    if variant not in _VARIANTS or model["schema"] != "late-island-rank-1":
        raise ValueError("Unrecognized island head or model format")
    cap = inputs["capacity"]
    if cap.shape != (model["dimension"],) * 3 or box_len != model["box_len"]:
        raise ValueError("Island inference requires its fitted grid and volume")
    q = _mean(base["xHI"], cap)
    blend = _stage(q)
    if not blend or not np.any(anchor["xHI"]):
        return anchor
    blend *= float(_stage_average(model["correction_weight"], q))
    if not blend:
        return anchor
    upper = local_bound(inputs["source"], cap, redshift, box_len)
    target, reserve = inventory.predict(model["inventory"], inputs, base, anchor, redshift, box_len)
    density = cap / np.mean(cap, dtype=np.float64)
    if variant == "ordinal":
        scores = _rank(model["ordinal"], inputs, base, anchor, upper, q, box_len)
    else:
        scores = _relative(anchor["xHI"], upper)
    curve = _stage_average(model["profiles"], q)
    field = _transport(scores, density, upper, target, curve)
    ion = (1. - field) if blend == 1. else blend * (1. - field) + (1. - blend) * anchor["xHII"]
    reserve = blend * np.longdouble(reserve) + (1. - blend) * np.longdouble(anchor["predicted_unabsorbed_photons"])
    emitted = np.sum(inputs["source"], dtype=np.longdouble)
    limit = min(emitted, np.sum(cap, dtype=np.longdouble))
    used = float(np.clip(emitted - reserve, 0., limit))
    if np.longdouble(used) > limit:
        used = float(np.nextafter(used, 0.))
    return dict(anchor, xHI=1.-ion, xHII=ion, predicted_unabsorbed_photons=float(reserve),
                predicted_absorbed_photons=used, absorption_efficiency=used / float(limit) if limit else 1.)
