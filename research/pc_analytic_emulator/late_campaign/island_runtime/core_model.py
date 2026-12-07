"""Paired ablations of cell weights and inputs in the existing ordinal neutral-field fit."""
from collections import Counter

import numpy as np
from scipy.ndimage import gaussian_filter

if __package__:
    from . import model as ordinal
else:
    import model as ordinal


FEATURE_SETS = ("full32", "compact8")
WEIGHTS = (.5, 1, 2, 4)
# Column offsets in ordinal._columns. Keeping compact8 nested in full32 allows
# a paired ablation with the very same training cells and physical projection.
_COMPACT = (0, 1, 2, 4, 5, 6, 7, 18)
COMPACT_NAMES = ("native_es_xHI", "v2_xHI", "wavelet_xHI", "local_upper_xHI",
                 "log_density", "log1p_source_per_atom", "log_v2_global_xHI",
                 "density_weighted_wavelet_4cMpc")
SCHEMA = "neutral-core-weight-ablation-v1"


def _compact_columns(inputs, base, anchor, upper, q, box):
    density = inputs["capacity"]
    density = np.asarray(density / density.mean(dtype=np.float64), dtype=np.float32)
    load = np.asarray(inputs["source"] / inputs["capacity"], dtype=np.float32)
    prior = np.asarray(anchor["xHI"], dtype=np.float32)
    yield np.asarray(inputs["native_es_xHI"], dtype=np.float32)
    yield np.asarray(base["xHI"], dtype=np.float32)
    yield prior
    yield np.asarray(upper, dtype=np.float32)
    yield np.log(density)
    yield np.log1p(load)
    yield np.full_like(density, np.log(max(q, 1.e-12)))
    sigma = 4. * len(density) / box
    yield (gaussian_filter(prior * density, sigma, mode="wrap")
           / gaussian_filter(density, sigma, mode="wrap"))


def _features(feature_set, inputs, base, anchor, upper, q, box, indices=None):
    full = feature_set == "full32"
    columns = ordinal._columns if full else _compact_columns
    n = upper.size if indices is None else len(indices)
    x = np.empty((n, 32 if full else 8), dtype=np.float32)
    for col, field in enumerate(columns(inputs, base, anchor, upper, q, box)):
        x[:, col] = field.ravel() if indices is None else field.ravel()[indices]
    return x


def _sample(seed, z, inputs, base, anchor, truth, upper):
    """Use exactly the existing ordinal sampler; retain absolute xHI at the sampled cells."""
    rng = np.random.default_rng([int(seed), int(round(1.e5 * z)), 7169])
    residual = truth > 1.e-5
    front = (base["xHI"] > 1.e-5) | (anchor["xHI"] > 1.e-5) | (inputs["native_es_xHI"] > .05)
    strata = ((~residual) & ~front, (~residual) & front, residual & (truth <= .1),
              (truth > .1) & (truth <= .5), (truth > .5) & (truth <= .9), truth > .9)
    ids = []
    for mask in strata:
        pool = np.flatnonzero(mask & (upper > 1.e-8))
        if len(pool):
            ids.append(rng.choice(pool, size=min(len(pool), 480), replace=False))
    if not ids:
        return None
    weights = np.concatenate([np.full(len(g), 1. / (len(g) * len(ids))) for g in ids])
    take = np.concatenate(ids)
    y = ordinal._relative(truth.ravel()[take], upper.ravel()[take]).astype(np.float32)
    return take, y, weights, truth.ravel()[take] > .9


def _cell_weights(original, strong, factor):
    if factor == 1 or not np.any(strong):
        return original
    weights = np.where(strong, original * factor, original)
    # Keep total contribution per snapshot (and subsequently per seed) identical.
    return weights * (np.sum(original) / np.sum(weights))


def _design(weights, feature_sets):
    weights, feature_sets = tuple(weights), tuple(feature_sets)
    if (not feature_sets or len(set(feature_sets)) != len(feature_sets)
            or set(feature_sets).difference(FEATURE_SETS)):
        raise ValueError("Expected distinct feature sets chosen from full32 and compact8")
    if (not weights or len(set(weights)) != len(weights)
            or any(not np.isfinite(w) or w <= 0 for w in weights)):
        raise ValueError("Cell weight multipliers must be distinct, positive and finite")
    return [(f"{features}_w{w:g}", features, float(w)) for features in feature_sets for w in weights]


def fit(examples, *, box_len=256., weights=WEIGHTS, feature_sets=FEATURE_SETS, reference=None, scope="late"):
    """Fit paired ranks to the original eight targets; train inventory and profiles once."""
    if scope not in ("late", "all_epochs"):
        raise ValueError("Expected scope late or all_epochs")
    if scope == "all_epochs" and reference is not None:
        raise ValueError("Whole-history fitting needs full observed profiles and trust weights")
    grid = _design(weights, feature_sets)
    bank_set = "full32" if any(f == "full32" for _, f, _ in grid) else "compact8"
    seen, rows, profiles, budgets, trust = set(), [], [], [], []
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
            raise ValueError("Expected paired cubes on the same geometry")
        if reference is None:
            budgets.append(ordinal.inventory.sample(seed, z, inputs, base, anchor, truth))
        q = ordinal._mean(base["xHI"], cap)
        if (scope == "late" and not ordinal._stage(q)) or not np.any(truth) or not np.any(anchor["xHI"]):
            continue
        upper = ordinal.local_bound(inputs["source"], cap, z, box_len)
        sampled = _sample(seed, z, inputs, base, anchor, truth, upper)
        if sampled is None:
            continue
        take, y, w, strong = sampled
        if reference is None:
            curve = ordinal._profile(truth, upper, cap / np.mean(cap, dtype=np.float64))
            if curve is None:
                continue
            profiles.append((seed, q, curve))
            trust.append((seed, q, ordinal._anchor_needs_correction(truth, anchor["xHI"], cap, box_len)))
        x = _features(bank_set, inputs, base, anchor, upper, q, box_len, take)
        rows.append((seed, z, x, y, w, strong))
    if not rows:
        raise ValueError("No positive, partially neutral training snapshots")
    rows.sort(key=lambda row: (row[0], row[1]))
    if reference is None:
        physics = dict(inventory=ordinal.inventory.fit(budgets),
                       profiles=sorted(profiles), correction_weight=sorted(trust))
    else:
        if (reference["dimension"] != shape[0] or reference["box_len"] != box_len
                or reference["training_snapshots"] != len(seen)
                or reference["positive_shape_snapshots"] != len(rows)
                or Counter(int(p[0]) for p in reference["profiles"]) != Counter(r[0] for r in rows)):
            raise ValueError("Frozen reference and training snapshot design differ")
        physics = {name: reference[name] for name in ("inventory", "profiles", "correction_weight")}
    heads = {}
    for name, features, factor in grid:
        training = [(seed, z, (x if features == bank_set else x[:, _COMPACT], y, _cell_weights(w, strong, factor)))
                    for seed, z, x, y, w, strong in rows]
        heads[name] = dict(network=ordinal._fit_rank(training), feature_set=features, core_weight=factor)
    return dict(schema=SCHEMA, scope=scope, heads=heads, physics=physics, dimension=shape[0], box_len=float(box_len),
                training_snapshots=len(seen), positive_shape_snapshots=len(rows), sampled_cells=sum(len(r[3]) for r in rows),
                sampled_highly_neutral_cells=sum(int(r[5].sum()) for r in rows))


def _rank(network, features, full_bank, compact):
    center, spread = (np.asarray(network[name], dtype="f4") for name in ("center", "spread"))
    w1, b1, w2, b2, w3, b3 = [np.asarray(p, dtype="f4") for p in network["layers"]]
    edges = np.r_[0., .5 * (ordinal._THRESHOLDS[1:] + ordinal._THRESHOLDS[:-1]), 1.]
    score = np.empty(len(features), dtype=np.float64)
    for start in range(0, len(score), 16384):
        block = features[start:start + 16384]
        if compact and full_bank:
            block = block[:, _COMPACT]
        x = np.ascontiguousarray(np.clip((block - center) / spread, -8., 8.))
        h = np.tanh(np.tanh(x @ w1 + b1) @ w2 + b2)
        logits = np.asarray(h @ w3 + b3, dtype=np.float64)
        probs = 1. / (1. + np.exp(-np.clip(logits[:, 1:], -30., 30.)))
        score[start:start + len(block)] = probs @ np.diff(edges) + .12 * logits[:, 0]
    return score


def predict_all(fit, inputs, base, anchor, redshift, box_len, *, variants=None):
    """Compute native features once and reconstruct each candidate with identical physics."""
    cap = inputs["capacity"]
    if (fit["schema"] != SCHEMA or cap.shape != (fit["dimension"],) * 3 or fit["box_len"] != box_len):
        raise ValueError("Model version or grid geometry differs from training")
    names = tuple(fit["heads"]) if variants is None else tuple(variants)
    if (not names or len(set(names)) != len(names)
            or any(n != "profile_only" and n not in fit["heads"] for n in names)):
        raise ValueError("Missing, repeated or unknown reconstruction variants")
    physics = fit["physics"]
    q = ordinal._mean(base["xHI"], cap)
    late_weight = ordinal._stage(q)
    whole_history = fit.get("scope", "late") == "all_epochs"
    blend = 1. if whole_history else late_weight
    # Each exact endpoint stays pinned to its parent. The all-epochs spatial
    # correction may operate anywhere between endpoints if training supported it.
    if blend and np.any(anchor["xHI"]) and not (whole_history and np.all(anchor["xHI"] == 1.)):
        blend *= float(ordinal._stage_average(physics["correction_weight"], q))
    else:
        blend = 0.
    if not blend:
        for name in names:
            yield name, anchor
        return
    upper = ordinal.local_bound(inputs["source"], cap, redshift, box_len)
    if late_weight:
        target, reserve = ordinal.inventory.predict(physics["inventory"], inputs, base, anchor, redshift, box_len)
    if whole_history and late_weight < 1.:
        # The late inventory estimator has no calibration in the early and middle
        # era. Preserve the parent inventory there and use the original smooth
        # transition in between, independently of the spatial ranking strength.
        parent_mass = ordinal._mean(anchor["xHI"], cap)
        parent_reserve = np.longdouble(anchor["predicted_unabsorbed_photons"])
        if late_weight:
            target = late_weight * target + (1. - late_weight) * parent_mass
            reserve = late_weight * np.longdouble(reserve) + (1. - late_weight) * parent_reserve
        else:
            target, reserve = parent_mass, parent_reserve
    density = cap / np.mean(cap, dtype=np.float64)
    curve = ordinal._stage_average(physics["profiles"], q)
    reserve = blend * np.longdouble(reserve) + (1. - blend) * np.longdouble(anchor["predicted_unabsorbed_photons"])
    emitted = np.sum(inputs["source"], dtype=np.longdouble)
    limit = min(emitted, np.sum(cap, dtype=np.longdouble))
    used = float(np.clip(emitted - reserve, 0., limit))
    if np.longdouble(used) > limit:
        used = float(np.nextafter(used, 0.))
    learned = [n for n in names if n != "profile_only"]
    if learned:
        full_bank = any(fit["heads"][n]["feature_set"] == "full32" for n in learned)
        bank = _features("full32" if full_bank else "compact8", inputs, base, anchor, upper, q, box_len)
    for name in names:
        if name == "profile_only":
            scores = ordinal._relative(anchor["xHI"], upper)
        else:
            head = fit["heads"][name]
            scores = _rank(head["network"], bank, full_bank, head["feature_set"] == "compact8")
        field = ordinal._transport(scores.reshape(cap.shape), density, upper, target, curve)
        ion = (1. - field) if blend == 1. else blend * (1. - field) + (1. - blend) * anchor["xHII"]
        yield name, dict(anchor, xHI=1.-ion, xHII=ion, predicted_unabsorbed_photons=float(reserve),
                         predicted_absorbed_photons=used, absorption_efficiency=used / float(limit) if limit else 1.)


def predict(fit, inputs, base, anchor, redshift, box_len, *, variant):
    return next(predict_all(fit, inputs, base, anchor, redshift, box_len, variants=(variant,)))[1]
