"""Training-only estimate of the total neutral inventory of a late coeval.

The input photon count gives a lower bound on the surviving neutral inventory.
A finite ray can leave the box, so a positive photon surplus alone does not
establish saturation. We learn full exhaustion and the residual mass separately.
"""
from __future__ import annotations

import numpy as np


_NAMES = ("base_mass_xHI", "photons_per_atom", "neutral_floor", "es_mass_xHI",
          "es_volume_xHI", "base_volume_xHI", "local_photon_deficit",
          "es_neutral_island_mass", "base_neutral_island_mass")
_EPS = 1.e-8


def budget_features(source, capacity, native_es_xhi, base_xhi):
    """Compute dimensionless box statistics in the same count units as the teacher."""
    source, atoms, es, base = (np.asarray(a, dtype=np.float64)
                               for a in (source, capacity, native_es_xhi, base_xhi))
    if (source.ndim != 3 or atoms.shape != source.shape or es.shape != source.shape
            or base.shape != source.shape or source.size == 0):
        raise ValueError("Expected four aligned, nonempty, three-dimensional arrays")
    if (not all(np.isfinite(x).all() for x in (source, atoms, es, base))
            or np.any(atoms <= 0) or np.any(source < 0) or
            any(float(x.min()) < 0 or float(x.max()) > 1 for x in (es, base))):
        raise ValueError("Input atom counts, photon counts or neutral fractions are invalid")
    total = np.sum(atoms, dtype=np.longdouble)
    photons = np.sum(source, dtype=np.longdouble)
    def mass(fraction):
        return np.sum(np.multiply(atoms, fraction, dtype=np.float64), dtype=np.longdouble) / total

    return np.array([mass(base), photons / total, max(0, (total - photons) / total),
                     mass(es), es.mean(), base.mean(),
                     np.maximum(atoms - source, 0).sum(dtype=np.longdouble) / total,
                     mass(es * (es > .5)), mass(base * (base > .5))], dtype=float)


def _scores(x):
    """Lower scores indicate less neutral gas or greater photon abundance."""
    return np.column_stack((x[:, 0], x[:, 3], x[:, 6], x[:, 7], x[:, 8],
                            1. / (1. + x[:, 1])))


def _cut(scores, saturated, seeds):
    """Place a cut inside the class gap, using at least two saturated realizations."""
    negatives = scores[~saturated]
    if not len(negatives):
        return None
    first_negative = negatives.min()
    supported = saturated & (scores < first_negative)
    if len(np.unique(seeds[supported])) < 2:
        return None
    last_positive = scores[supported].max()
    # In log space a vanishing baseline tail does not get half the first
    # nonzero training value as an arbitrary absolute tolerance.
    middle = np.expm1((np.log1p(last_positive / _EPS) +
                       np.log1p(first_negative / _EPS)) / 2) * _EPS
    return float(np.clip(middle, last_positive, np.nextafter(first_negative, -np.inf)))


def _endpoint(x, saturated, seeds):
    """Select a scalar classifier with no false positive in held-out training seeds."""
    # Only photon-feasible examples can be confused with a true endpoint.
    ok = x[:, 2] == 0
    x, saturated, seeds = x[ok], saturated[ok], seeds[ok]
    ids = np.unique(seeds)
    if (len(np.unique(seeds[saturated])) < 3 or len(np.unique(seeds[~saturated])) < 2):
        return None
    best = None
    for index, score in enumerate(_scores(x).T):
        recovered = []
        for seed in ids:
            hold = seeds == seed
            cut = _cut(score[~hold], saturated[~hold], seeds[~hold])
            if cut is None:
                break
            flagged = score[hold] <= cut
            if np.any(flagged & ~saturated[hold]):
                break
            if saturated[hold].any():
                recovered.append(float(np.mean(flagged[saturated[hold]])))
        else:
            recall = float(np.mean(recovered))
            if recall > 0 and (best is None or recall > best["train_loo_seed_recall"]):
                threshold = _cut(score, saturated, seeds)
                if threshold is not None:
                    best = {"index": index, "threshold": threshold,
                            "train_loo_seed_recall": recall}
    return best


def _coordinates(x):
    """Compact native predictors. Use log coordinates to resolve small positive tails."""
    return np.column_stack((np.log(x[:, 0] + _EPS), np.log1p(x[:, 1]),
                            np.log(x[:, 3] + _EPS), np.log(x[:, 6] + _EPS)))


def fit_budget(features, teacher_neutral_mass_fractions, saturated, seeds):
    """Fit using training seeds only. The result contains plain JSON types."""
    x = np.asarray(features, dtype=float)
    y = np.asarray(teacher_neutral_mass_fractions, dtype=float)
    flags, groups = np.asarray(saturated), np.asarray(seeds)
    if (x.ndim != 2 or x.shape[1] != len(_NAMES) or not x.shape[0]
            or any(v.shape != (len(x),) for v in (y, flags, groups))
            or flags.dtype != np.bool_ or not np.issubdtype(groups.dtype, np.integer)
            or not np.isfinite(x).all() or not np.isfinite(y).all()
            or np.any((y < 0) | (y > 1)) or np.any(x < 0)
            or np.any(x[:, [0, 2, 3, 4, 5, 6, 7, 8]] > 1)
            or np.any(flags != (y == 0)) or np.any(y + 2.e-12 < x[:, 2])):
        raise ValueError("Budget features and exact saturation labels must be aligned and physical")

    endpoint = _endpoint(x, flags, groups)
    keep = ~flags
    # Learn the positive residual above the photon-counting lower bound,
    # rather than learning the mean neutral fraction again when S << A.
    free = np.maximum(x[keep, 0] - x[keep, 2], 0.)
    desired = np.maximum(y[keep] - x[keep, 2], 0.)
    coords = _coordinates(x[keep])
    if len(coords):
        # A nearly constant training coordinate must not become arbitrarily dominant.
        span = np.maximum(np.ptp(coords, axis=0), .25)
    else:
        span = np.ones(4)
    return {"schema": 1, "features": list(_NAMES), "endpoint": endpoint,
            "coordinates": coords.tolist(), "span": span.tolist(),
            "positive_neutral_mass": y[keep].tolist(),
            "log_adjustments": (np.log(desired + _EPS) - np.log(free + _EPS)).tolist(),
            "seeds": groups[keep].tolist()}


def predict_neutral_mass(model, features):
    """Predict mass-weighted residual xHI before the spatial model redistributes it."""
    x = np.asarray(features, dtype=float)
    if (model["schema"] != 1 or model["features"] != list(_NAMES)
            or x.shape != (len(_NAMES),) or not np.isfinite(x).all()):
        raise ValueError("Invalid fitted budget or native predictors")
    base, load, floor = x[:3]
    if load == 0:
        return 1.
    endpoint = model["endpoint"]
    if floor == 0 and endpoint is not None:
        if _scores(x[None, :])[0, endpoint["index"]] <= endpoint["threshold"]:
            return 0.

    train = np.asarray(model["coordinates"])
    if not len(train):
        return float(np.clip(base, floor, 1.))
    seed = np.asarray(model["seeds"])
    coord = _coordinates(x[None, :])[0]
    distance = np.linalg.norm((train - coord) / model["span"], axis=1)
    # Adjacent outputs of one seed are correlated. At most two neighbours per
    # realization contribute, so a densely sampled seed cannot swamp the fit.
    nearest = []
    for group in np.unique(seed):
        ids = np.flatnonzero(seed == group)
        nearest.extend(ids[np.argsort(distance[ids], kind="stable")[:2]])
    nearest = np.asarray(nearest)
    # Compact support returns the baseline at distant, unrepresented conditions.
    d = distance[nearest]
    weights = np.maximum(1 - d, 0.) ** 2 / np.maximum(d, 1.e-6) ** 2
    if weights.sum() == 0:
        return float(np.clip(base, floor, 1.))
    weights /= weights.sum()
    if base == 0 and floor == 0:
        # Preserve the original endpoint outside the support of *missed neutral*
        # training cases; only such a neighbour can contradict a zero prediction.
        zero_base = train[nearest, 0] == np.log(_EPS)
        supported = (weights > 0) & zero_base
        if not supported.any():
            return 0.
        values = np.asarray(model["positive_neutral_mass"])[nearest]
        return float(np.average(values[supported], weights=weights[supported]))
    log_change = float(weights @ np.asarray(model["log_adjustments"])[nearest])
    free = max(0., base - floor)
    corrected = (free + _EPS) * np.exp(log_change) - _EPS
    new_mass = np.clip(floor + max(0., corrected), floor, 1.)
    # A regression must not declare complete ionization by numeric clipping.
    if floor == 0 and new_mass == 0 and base > 0:
        new_mass = min(base, _EPS)
    return float(new_mass)
