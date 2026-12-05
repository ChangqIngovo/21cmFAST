"""Fit the residual neutral inventory across its full physically allowed interval."""
import numpy as np

from research.pc_analytic_emulator.late_campaign.neural_runtime import budget as frozen_budget


# Neutral fractions below this absolute scale are approximately linear in the fit.
_FRACTION_SCALE = 1.e-4
_NEIGHBORS = 24
_RIDGE = .03
_ROUNDOFF = 1.e-12


def observe(native, source, capacity, z, upper, baseline_mass):
    """Record three dimensionless native statistics and the fixed-budget prediction."""
    _, c, _, global_features, (atoms, photons, lower, ceiling) = frozen_budget._snapshot(
        native, source, capacity, z, upper)
    if not np.isfinite(baseline_mass) or not lower-_ROUNDOFF <= baseline_mass <= ceiling+_ROUNDOFF:
        raise ValueError("Baseline neutral mass is outside the native inventory bounds")
    native_mass = float(np.sum(np.asarray(native)*c, dtype=np.longdouble)/atoms)
    features = [float(np.log1p(global_features[0])), float(global_features[1]),
                float(np.log1p(native_mass/_FRACTION_SCALE))]
    return dict(features=features, baseline_mass=float(baseline_mass),
                lower=float(lower), ceiling=float(ceiling),
                # Preserve cancellation precision in the reserve at early epochs.
                atoms=str(atoms), photons=str(photons))


def _encoded_mass(mass, record):
    width = record["ceiling"]-record["lower"]
    excess = np.clip(mass-record["lower"], 0., width)
    return float(np.log1p(excess/_FRACTION_SCALE)/np.log1p(width/_FRACTION_SCALE))


def fit(records):
    """Fit from (native record, teacher mass) pairs. Train/dev separation is upstream."""
    features, residuals, exhausted = [], [], []
    count = 0
    for rec, target in records:
        count += 1
        lower, ceiling = rec["lower"], rec["ceiling"]
        if not np.isfinite(target) or not lower-_ROUNDOFF <= target <= ceiling+_ROUNDOFF:
            raise ValueError("Teacher neutral mass is outside the native inventory bounds")
        if ceiling - lower <= _ROUNDOFF:
            continue
        features.append(rec["features"])
        residuals.append(_encoded_mass(target, rec)-_encoded_mass(rec["baseline_mass"], rec))
        exhausted.append(bool(target == 0.))
    if count == 0:
        raise ValueError("No budget training records")
    x = np.asarray(features, dtype=float).reshape(-1, 3)
    # Scale each coordinate independently using only training inputs.
    scale = np.maximum(np.ptp(x, axis=0), 1.e-6) if len(x) else np.ones(3)
    return dict(schema="bounded-neutral-residual-1", training_count=count, scale=scale.tolist(),
                points=(x/scale).tolist(), residuals=residuals, exhausted=exhausted)


def _target(model, rec):
    lower, ceiling = rec["lower"], rec["ceiling"]
    baseline = float(np.clip(rec["baseline_mass"], lower, ceiling))
    if ceiling - lower <= _ROUNDOFF or not model["points"]:
        return baseline
    delta = np.asarray(model["points"]) - np.asarray(rec["features"])/np.asarray(model["scale"])
    distance = np.linalg.norm(delta, axis=1)
    # Include distance ties so repeated inputs cannot depend on seed order.
    index = min(_NEIGHBORS, len(delta)) - 1
    width = max(float(np.partition(distance, index)[index]), 1.e-8)
    near = distance <= width
    if lower == 0. and np.all(np.asarray(model["exhausted"])[near]):
        return 0.

    # A local affine ridge fit interpolates the correction. Keep the intercept
    # unpenalized and center the coordinates on the actual query.
    d = delta[near]/width
    w = np.exp(-2.*np.sum(d*d, axis=1))
    design = np.column_stack((np.ones(len(w)), d))
    y = np.asarray(model["residuals"])[near]
    lhs = (design.T*w) @ design + np.diag([0.] + [_RIDGE*w.sum()]*3)
    correction = np.linalg.solve(lhs, design.T @ (w*y))[0]
    encoded = np.clip(_encoded_mass(baseline, rec) + correction, 0., 1.)
    excess = _FRACTION_SCALE*np.expm1(encoded*np.log1p((ceiling-lower)/_FRACTION_SCALE))
    return float(np.clip(lower + excess, lower, ceiling))


def predict(model, record):
    """Return bounded mass and unabsorbed photons using only the native record."""
    if model["schema"] != "bounded-neutral-residual-1":
        raise ValueError("Unrecognized neutral budget model")
    q = _target(model, record)
    atoms, photons = (np.longdouble(record[k]) for k in ("atoms", "photons"))
    # Emitted minus absorbed. The two forms limit cancellation on either side
    # of one emitted photon per atom.
    if photons < atoms:
        reserve = photons - atoms*(1.-np.longdouble(q))
    else:
        reserve = photons-atoms + atoms*q
    return q, float(np.clip(reserve, 0., photons))
