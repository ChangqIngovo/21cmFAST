"""Diagnostic intervention on the scalar passed to the frozen spatial decoder."""
import numpy as np

from research.pc_analytic_emulator.late_campaign.neural_runtime import budget, field, network, projection
from research.pc_analytic_emulator.late_campaign.neural_runtime.serve import bounded_field


_ATOL = 64 * np.finfo(float).eps


def neutral_mass(neutral, capacity):
    """Atom-weighted neutral fraction on the native grid."""
    y, c = (np.asarray(a, dtype=np.float64) for a in (neutral, capacity))
    if (y.shape != c.shape or not y.size or not np.isfinite(y).all() or not np.isfinite(c).all()
            or np.any((y < 0) | (y > 1)) or np.any(c <= 0)):
        raise ValueError("Expected aligned neutral fractions and positive atom capacities")
    return float(np.sum(y*c, dtype=np.longdouble) / np.sum(c, dtype=np.longdouble))


def _budget_trace(model, atoms, lower, ceiling, features, c, u, base, far, teacher):
    """Evaluate the production gain family, including its discrete zero-inventory branch."""
    scaled = (features - np.asarray(model["origin"])) / np.asarray(model["span"])
    x = np.clip(scaled, 0., 1.)
    radial, _, _ = budget._radial(x[None, :], np.asarray(model["centers"]))
    w = np.asarray(model["weights"])
    gain_raw = float((radial @ w[:-3])[0] + w[-3] + x @ w[-2:])
    gain = np.clip(gain_raw, -1., 1.)

    def before_fallback(g):
        return np.sum(c * np.clip(base + g * far, 0., u), dtype=np.longdouble) / atoms

    # far >= 0, so the unclamped scalar response is continuous and monotone.
    raw_lo, raw_hi, raw_fit = (before_fallback(g) for g in (-1., 1., gain))
    lo, hi = (float(np.clip(q, lower, ceiling)) for q in (raw_lo, raw_hi))
    replace_zero = lower == 0 and (not model["terminal"] or np.any(np.minimum(base, u) > 0))
    zero_value = float(np.clip(model["unresolved_mass"] if replace_zero else 0., lower, ceiling))
    fitted = float(np.clip(zero_value if raw_fit == 0 else raw_fit, lower, ceiling))
    # The attainable set can be an interval open at zero plus a disconnected
    # fallback value. An arbitrarily small error does not guarantee exact saturation.
    gaps = []
    if raw_hi > 0:
        gaps.append(max(0., lo-teacher, teacher-hi))
    if raw_lo == 0:
        gaps.append(abs(teacher-zero_value))
    gap = min(gaps)
    zero_reachable = bool(raw_lo == 0 and zero_value == 0.)
    return dict(baseline_target_mass=fitted, gain_mass_min=lo, gain_mass_max=hi,
                zero_branch_mass=zero_value if raw_lo == 0 else None,
                fitted_gain=float(gain), unclipped_gain=gain_raw, gain_on_boundary=bool(abs(gain) == 1.),
                features_outside_fit_range=bool(np.any(x != scaled)),
                fallback_applied=bool(raw_fit == 0 and replace_zero), zero_reachable=zero_reachable,
                teacher_mass_reachable=zero_reachable if teacher == 0. else bool(gap <= _ATOL),
                best_gain_mass_error_infimum=gap)


def predict_pair(weights, native, source, capacity, z, upper, teacher_mass, *, box_len=256.):
    """Return baseline field and reserve, mass-oracle field and scalar budget diagnostics.

    The caller supplies just one teacher-derived number. The weighted inventory
    intervention does not predict an independent reserve of unabsorbed photons.
    gain_mass_min/max bracket the clipped gain response before zero replacement.
    """
    s, c, u, features, (atoms, photons, lower, ceiling) = budget._snapshot(native, source, capacity, z, upper)
    if (np.ndim(teacher_mass) != 0 or not np.isfinite(teacher_mass) or not 0 <= teacher_mass <= 1
            or teacher_mass < lower - _ATOL or teacher_mass > ceiling + _ATOL):
        raise ValueError("Teacher mass exceeds the photon budget or local cell capacity bounds")
    if ceiling == 0. and teacher_mass != 0.:
        raise ValueError("Positive teacher mass on an exactly exhausted grid")
    target = float(min(teacher_mass, ceiling))
    baseline, reserve = network.predict(weights, native, source, capacity, z, upper, box_len=box_len)
    baseline = bounded_field(baseline, u)

    if photons == 0 or ceiling == 0:
        fixed = 1. if photons == 0 else 0.
        oracle = projection.project(u, c, target, u)
        trace = dict(baseline_target_mass=fixed, gain_mass_min=fixed, gain_mass_max=fixed,
                     zero_branch_mass=None, fitted_gain=None, unclipped_gain=None, gain_on_boundary=None,
                     features_outside_fit_range=None, fallback_applied=False, zero_reachable=fixed == 0.,
                     teacher_mass_reachable=abs(fixed-target) <= _ATOL,
                     best_gain_mass_error_infimum=abs(fixed-target))
    else:
        context = field.exposure(s, c)
        base, far = budget._doses(s, c, context)
        trace = _budget_trace(weights["budget"], atoms, lower, ceiling, features, c, u, base, far, target)
        # Use the original decoder with its calibrated anchors and bounded
        # projection. A uniform rescaling of the exported baseline grid would
        # implement a different intervention.
        if target == 0.:
            oracle = np.zeros_like(c)
        else:
            oracle = field.predict(weights["field"], native, s, c, z, u, box_len=box_len,
                                   exposure=context, target=target)
    oracle = bounded_field(oracle, u)
    q_base, q_oracle = (neutral_mass(y, c) for y in (baseline, oracle))
    if abs(q_base - trace["baseline_target_mass"]) > _ATOL:
        raise ValueError("Budget trace disagrees with the frozen production prediction")
    if abs(q_oracle - teacher_mass) > _ATOL:
        raise ValueError("Mass projection failed to realize the requested neutral inventory")
    trace.update(physical_mass_min=float(lower), physical_mass_max=float(ceiling),
                 teacher_target_mass=float(teacher_mass), oracle_realized_mass=q_oracle)
    return baseline, reserve, oracle, trace
