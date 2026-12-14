"""Diagnostic histories and raw matched-xHI spectra for physical coevals.

Use decreasing redshift order and piecewise linear interpolation of xHI(z)
and shell Delta²(z) separately for each member of a comparison. No selection
gate depends on interpolation. Missing epochs are never bridged.
"""

from collections import defaultdict
from itertools import pairwise

TARGETS = (0.9, 0.8, 0.5, 0.3, 0.1, 0.05, 0.01)
_EPS = 1e-12


def snapshot(field):
    """Keep only means and raw spectrum samples before streaming shell tables."""
    bins = field["power"]["bins"]
    return {
        "volume": (field["mean_xhi"], field["reference_xhi"]),
        "mass": (field["mass_xhi"], field["reference_mass_xhi"]),
        "shells": tuple((b["k"], b["modes"], b["primary"]) for b in bins),
        "powers": tuple(
            tuple(b[key] for b in bins)
            for key in ("prediction_power", "reference_power")
        ),
    }


def _steps(epochs, values):
    steps = [
        (a, b, values[b][0] - values[a][0], values[b][1] - values[a][1])
        for a, b in pairwise(epochs)
        if a in values and b in values
    ]
    worst = max(steps, key=lambda s: abs(s[2] - s[3]), default=None)
    return {
        "expected_epochs": len(epochs),
        "available_epochs": len(values),
        "adjacent_steps": len(steps),
        "complete": len(values) == len(epochs),
        "prediction_reversals": sum(s[2] > _EPS for s in steps) if steps else None,
        "reference_reversals": sum(s[3] > _EPS for s in steps) if steps else None,
        "max_abs_step_error_xhi": abs(worst[2] - worst[3]) if worst else None,
        "worst_z_start": worst[0] if worst else None,
        "worst_z_end": worst[1] if worst else None,
    }


def _crossing(epochs, values, target, side):
    """Require a unique downward crossing, counting an exact hit only once."""
    if len(values) != len(epochs):
        return "incomplete", None
    if len(epochs) < 2:
        return "unavailable", None
    diff = [values[z][side] - target for z in epochs]
    exact = [i for i, d in enumerate(diff) if abs(d) <= _EPS]
    spans = [
        i
        for i, (a, b) in enumerate(pairwise(diff))
        if abs(a) > _EPS and abs(b) > _EPS and a * b < 0
    ]
    if len(exact) + len(spans) > 1:
        return "ambiguous", None
    if exact:
        i = exact[0]
        if (i and diff[i - 1] < 0) or (i + 1 < len(diff) and diff[i + 1] > 0):
            return "touch_or_reversal", None
        return "exact", (epochs[i], epochs[i], 0.0)
    if not spans:
        return "unbracketed", None
    i = spans[0]
    if diff[i] < 0:
        return "reversed", None
    return "interpolated", (epochs[i], epochs[i + 1], diff[i] / (diff[i] - diff[i + 1]))


def _at(bracket, value):
    a, b, fraction = bracket
    return (1 - fraction) * value(a) + fraction * value(b)


def _power(emit, key, data, p, r):
    if p is None or r is None:
        return "unavailable", []
    shells = data[p[0]]["shells"]
    if not shells or any(data[z]["shells"] != shells for z in (*p[:2], *r[:2])):
        return "missing_or_mismatched_shells", []
    errors = []
    for i, (k, modes, primary) in enumerate(shells):
        forecast = _at(p, lambda z, i=i: data[z]["powers"][0][i])
        reference = _at(r, lambda z, i=i: data[z]["powers"][1][i])
        error = forecast / reference - 1 if reference > 0 else None
        if error is not None:
            errors.append((primary, abs(error)))
        emit(
            "matched_power",
            {
                **key,
                "k_cMpc_inv": k,
                "modes": modes,
                "primary": primary,
                "prediction_delta2": forecast,
                "reference_delta2": reference,
                "signed_raw": error,
            },
        )
    status = "defined" if len(errors) == len(shells) else "undefined_shells"
    return status, errors


def write(emit, physical, series):
    """Write step and matched-power diagnostics without changing coeval gates."""
    planned = defaultdict(set)
    for seed, z in physical.values():
        planned[seed].add(z)
    for (seed, arm, mode), data in sorted(series.items()):
        epochs = sorted(planned[seed], reverse=True)
        for weight in ("volume", "mass"):
            key = {"seed": seed, "arm": arm, "model": mode, "weighting": weight}
            values = {z: row[weight] for z, row in data.items()}
            emit("history", {**key, **_steps(epochs, values)})
            for target in TARGETS:
                ps, p = _crossing(epochs, values, target, 0)
                rs, r = _crossing(epochs, values, target, 1)
                zp = _at(p, float) if p else None
                zr = _at(r, float) if r else None
                label = {
                    **key,
                    "target_xhi": target,
                    "prediction_status": ps,
                    "reference_status": rs,
                    "prediction_z": zp,
                    "reference_z": zr,
                    "delta_z": zp - zr if p and r else None,
                }
                status, errors = _power(emit, label, data, p, r)
                emit(
                    "crossings",
                    {
                        **label,
                        "power_status": status,
                        "defined_shells": len(errors),
                        "primary_raw_max": max(
                            (v for b, v in errors if b), default=None
                        ),
                        "all_shell_raw_max": max((v for _, v in errors), default=None),
                    },
                )
