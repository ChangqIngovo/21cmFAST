"""Learn the late global photon budget independently of the spatial correction."""
import numpy as np

from research.pc_analytic_emulator import late_budget
from research.pc_analytic_emulator.late_candidate import late_weight


def fit(samples):
    """Fit on training snapshots (native, source, capacity, teacher, frozen, seed)."""
    features, targets, seeds = [], [], []
    for native, src, cap, teacher, frozen, seed in samples:
        features.append(late_budget.budget_features(src, cap, native, frozen))
        teacher = np.asarray(teacher)
        if (teacher.shape != np.shape(cap) or not np.isfinite(teacher).all()
                or teacher.min() < 0. or teacher.max() > 1.):
            raise ValueError("Expected an aligned teacher neutral-fraction field")
        target = np.sum(np.multiply(teacher, cap, dtype=np.longdouble)) / np.sum(cap, dtype=np.longdouble)
        targets.append(float(target))
        seeds.append(seed)
    head = late_budget.fit_budget(features, targets, np.asarray(targets) == 0., seeds)
    return {"schema": "late-correction-budget-1", "head": head, "training_seeds": sorted(set(map(int, seeds))),
            "endpoint_trained": head["endpoint"] is not None}


def predict(model, native, source, cap, frozen, frozen_reserve, upper):
    """Return mean neutral mass fraction and predicted count of unabsorbed photons."""
    if model.get("schema") != "late-correction-budget-1":
        raise ValueError("Unknown correction-budget schema")
    if frozen_reserve is None or not np.isfinite(frozen_reserve) or frozen_reserve < 0:
        raise ValueError("A finite nonnegative frozen photon reserve is required")
    f = late_budget.budget_features(source, cap, native, frozen)
    upper = np.asarray(upper)
    if (upper.shape != np.shape(cap) or not np.isfinite(upper).all()
            or upper.min() < 0. or upper.max() > 1.):
        raise ValueError("Invalid local upper bounds")
    atoms = np.sum(cap, dtype=np.longdouble)
    photons = np.sum(source, dtype=np.longdouble)
    # Subtract at field precision before averaging so faint sources retain their ledger.
    def absorbed(field):
        return np.sum(np.multiply(cap, np.subtract(1., field, dtype=np.longdouble), dtype=np.longdouble))

    tolerance = 32 * np.finfo(float).eps * atoms
    if (frozen_reserve > photons + tolerance
            or abs(photons - np.longdouble(frozen_reserve) - absorbed(frozen)) > tolerance + photons * 1.e-12):
        raise ValueError("Frozen field disagrees with its independently predicted photon reserve")
    lower = max(np.longdouble(0.), (atoms - photons) / atoms)
    ceiling = np.sum(np.multiply(cap, upper, dtype=np.longdouble)) / atoms
    if lower > ceiling + tolerance / atoms:
        raise ValueError("No neutral inventory satisfies photon availability and local absorption")
    base = f[0]
    if base > ceiling + tolerance / atoms or base < lower - tolerance / atoms:
        raise ValueError("Frozen inventory outside physical bounds")
    w = late_weight(base)
    if w == 0:
        return float(min(ceiling, max(lower, base))), float(frozen_reserve)
    fitted = late_budget.predict_neutral_mass(model["head"], f)
    fitted = np.clip(np.longdouble(fitted), min(lower, ceiling), ceiling)
    # Compute reserve from the scalar fit, before generating the spatial field.
    fitted_reserve = np.clip(photons - atoms * (1. - fitted), 0., photons)
    target = (1. - w) * base + w * fitted
    reserve = (1. - w) * np.longdouble(frozen_reserve) + w * fitted_reserve
    return float(np.clip(target, min(lower, ceiling), ceiling)), float(reserve)
