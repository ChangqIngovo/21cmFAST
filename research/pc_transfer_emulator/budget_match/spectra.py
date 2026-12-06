"""Real-space neutral-hydrogen spectra and comparisons at equal volume xHI."""
import math

import numpy as np

from research.pc_field_emulator.evaluation import shell_spectra


GEOMETRY = ("k_cMpc_inv", "modes", "edges_cMpc_inv", "k_nyquist", "primary_shell")
SLOPES = ("falling", "rising")
METHODS = ("ES", "PC")


def spectra(xhi, capacity, box=256.):
    """Dimensionless power of B=xHI*(1+delta) in a periodic cubic box (cMpc).

    The supplied capacity is 1+delta. In the saturated-spin-temperature
    approximation this real-space field omits RSD and the redshift-dependent
    mK prefactor. Each nonzero Fourier mode up to the axial Nyquist frequency
    enters one shell, and mode counts include both Hermitian partners. The primary
    range retains whole shells with upper bound at or below half Nyquist.
    """
    xhi = np.asarray(xhi, dtype=np.float64)
    capacity = np.asarray(capacity, dtype=np.float64)
    if capacity.shape != xhi.shape or not np.all(np.isfinite(capacity)):
        raise ValueError("Capacity and xHI must be finite and share a grid")
    if np.any(capacity < 0) or not np.any(capacity > 0):
        raise ValueError("Capacity must be nonnegative with a positive total")
    if not np.all(np.isfinite(xhi)) or np.any(xhi < 0) or np.any(xhi > 1):
        raise ValueError("Expected a finite neutral fraction in [0, 1]")
    result = shell_spectra({"teacher": xhi * capacity}, box)
    width = result["shell_width_cMpc_inv"]
    nyquist = result["k_max_cMpc_inv"]
    centers = np.floor(np.asarray(result["k_cMpc_inv"]) / width + 0.5)
    edges = [[float((j - 0.5) * width), min(float((j + 0.5) * width), nyquist)]
             for j in centers]
    return {"xhi_volume": float(np.mean(xhi)), "delta2_B": result["Delta2_teacher"],
            "k_cMpc_inv": result["k_cMpc_inv"], "modes": result["modes"],
            "edges_cMpc_inv": edges, "k_nyquist": nyquist,
            "primary_shell": [hi <= nyquist / 2 for _, hi in edges]}


def _same_shells(template, candidate):
    if any(not np.array_equal(template[k], candidate[k]) for k in GEOMETRY):
        raise ValueError("All epochs and models must use identical physical shells and mode counts")
    power = np.asarray(candidate["delta2_B"])
    if (power.shape != (len(template["modes"]),) or not np.all(np.isfinite(power))
            or np.any(power < 0)):
        raise ValueError("Shell power must be finite and nonnegative on the specified grid")


def match_history(history, target):
    """Interpolate auto-power linearly in volume-averaged xHI, shell by shell.

    history contains (redshift, spectra()) for one realization and model.
    A repeated exact crossing or a plateau at the target is ambiguous, as is
    any second crossing in a nonmonotone history. No extrapolation is used.
    """
    if not math.isfinite(target) or not 0 <= target <= 1:
        raise ValueError("Target volume xHI must be finite and in [0, 1]")
    history = sorted(history, key=lambda r: r[0], reverse=True)
    zs = [float(z) for z, _ in history]
    if not history or not all(map(math.isfinite, zs)) or len(set(zs)) != len(zs):
        raise ValueError("A history needs unique finite redshifts")
    fractions = [s["xhi_volume"] for _, s in history]
    if any(not math.isfinite(x) or not 0 <= x <= 1 for x in fractions):
        raise ValueError("Invalid snapshot volume xHI")
    for _, candidate in history:
        _same_shells(history[0][1], candidate)
    crossings = [(i, i) for i, x in enumerate(fractions) if x == target]
    crossings.extend((i, i+1) for i, (a, b) in enumerate(zip(fractions, fractions[1:]))
                     if min(a, b) < target < max(a, b))
    result = dict(status="unbracketed", crossings=len(crossings), z_at_xhi=None,
                  z_earlier=None, z_later=None, xhi_earlier=None, xhi_later=None,
                  weight_later=None, delta2_B=None, delta2_B_earlier=None, delta2_B_later=None)
    if len(crossings) != 1:
        if crossings:
            result["status"] = "multiple_crossings"
        return result
    i, j = crossings[0]
    a, b = fractions[i], fractions[j]
    weight = 0. if i == j else (target-a) / (b-a)
    first = np.asarray(history[i][1]["delta2_B"])
    last = np.asarray(history[j][1]["delta2_B"])
    result.update(status="exact" if i == j else "interpolated", z_earlier=zs[i],
                  z_later=zs[j], xhi_earlier=a, xhi_later=b, weight_later=weight,
                  z_at_xhi=(1-weight)*zs[i] + weight*zs[j],
                  delta2_B=((1-weight)*first + weight*last).tolist(),
                  delta2_B_earlier=first.tolist(), delta2_B_later=last.tolist())
    return result


def _ratio(numerator, denominator):
    return None if numerator is None or not denominator else numerator / denominator


def match_histories(histories, targets=(.9, .75, .5, .25, .1)):
    """Compare one seed's falling/rising ES and PC auto-powers at matched volume xHI.

    histories is keyed by (slope, method) pairs. Results contain one row per
    target and occupied shell. All four methods independently choose the
    crossing in their own history. Null ratios flag missing or ambiguous
    crossings and exactly zero denominators.
    """
    arms = [(s, m) for s in SLOPES for m in METHODS]
    if set(arms) != set(histories) or not all(len(histories[a]) for a in arms):
        raise ValueError("Expected one nonempty history for each falling/rising ES/PC arm")
    reference = histories[arms[0]][0][1]
    for arm in arms:
        _same_shells(reference, histories[arm][0][1])
    rows = []
    for target in targets:
        matched = {a: match_history(histories[a], target) for a in arms}
        provenance = {f"{s}_{m}_{k}": val for (s, m), result in matched.items()
                      for k, val in result.items() if not k.startswith("delta2_B")}
        for i, k in enumerate(reference["k_cMpc_inv"]):
            row = dict(target_xhi=target, k_cMpc_inv=k, modes=reference["modes"][i],
                       k_lower=reference["edges_cMpc_inv"][i][0],
                       k_upper=reference["edges_cMpc_inv"][i][1],
                       k_nyquist=reference["k_nyquist"],
                       primary_shell=reference["primary_shell"][i], **provenance)
            power = {a: None if r["delta2_B"] is None else r["delta2_B"][i]
                     for a, r in matched.items()}
            for (s, m), p in power.items():
                row[f"{s}_{m}_delta2_B"] = p
                for endpoint in ("earlier", "later"):
                    values = matched[s, m][f"delta2_B_{endpoint}"]
                    row[f"{s}_{m}_delta2_B_{endpoint}"] = None if values is None else values[i]
            for s in SLOPES:
                row[f"{s}_PC_over_ES"] = _ratio(power[s, "PC"], power[s, "ES"])
            for m in METHODS:
                row[f"{m}_rising_over_falling"] = _ratio(power["rising", m], power["falling", m])
            rows.append(row)
    return rows
