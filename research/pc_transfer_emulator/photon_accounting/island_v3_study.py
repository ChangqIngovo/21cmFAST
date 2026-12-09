"""Fit and assess photon-conserving neutral fields against matched angular references."""

import itertools
from importlib import import_module

import numpy as np

from research.pc_analytic.packed_reference import TOLERANCE
from research.pc_field_emulator.evaluation import shell_spectra

from .island_score import _islands, _mask_scores

MODELS = {
    "transport_surrogate": "island_transport_surrogate",
    "monotone_surrogate": "island_monotone_surrogate",
}
POWER_TOL, GRID_TARGET, ISLAND_TARGET = 0.05, 0.95, 0.95
RESERVE_RTOL, RESERVE_ATOL_PER_H = 0.05, 1e-7
LEDGER_TOL, MONOTONE_TOL = 1e-9, 1e-9


def fit_family(
    samples, *, redshift, box_len, training_seeds, names=None, extra_exposures=None
):
    """Fit all candidates on the same permitted training fields."""
    fields = list(samples)
    if {x[0] for x in fields} != set(training_seeds):
        raise ValueError("Training samples and declared seeds differ")
    options = {}
    if extra_exposures is not None:
        traces = list(extra_exposures)
        if len(traces) != len(fields):
            raise ValueError(
                "Every training coeval needs a corresponding exposure trace"
            )
        for row, trace in zip(fields, traces, strict=True):
            s, c = row[1:3]
            doses = [d for d, _, _ in trace]
            if doses != sorted(set(doses)) or any(
                type(d) is not int or not 0 < d < 32 for d in doses
            ):
                raise ValueError("Expected ordered intermediate dose checkpoints")
            for dose, xhi, reserve in trace:
                if (
                    xhi.shape != c.shape
                    or not np.isfinite(xhi).all()
                    or np.any((xhi < 0) | (xhi > 1))
                    or not np.isfinite(reserve)
                    or reserve < 0
                ):
                    raise ValueError("Invalid fine training exposure")
                emitted = s.sum(dtype=np.longdouble) * (dose / 32)
                closed = ((1.0 - xhi) * c).sum(dtype=np.longdouble) + reserve * c.sum(
                    dtype=np.longdouble
                )
                if abs(closed - emitted) > max(1.0, emitted) * 2e-10:
                    raise ValueError(
                        "Training trace does not match its coeval inventory"
                    )
        options["extra_exposures"] = traces
    names = tuple(MODELS) if names is None else tuple(names)
    if (
        not names
        or len(set(names)) != len(names)
        or any(n not in MODELS for n in names)
    ):
        raise ValueError("Expected distinct registered candidates")
    return {
        name: import_module("." + MODELS[name], __package__).fit(
            fields,
            redshift=redshift,
            box_len=box_len,
            training_seeds=training_seeds,
            **options,
        )
        for name in names
    }


def predict_native(name, model, s, c, *, redshift, box_len, threads=1):
    """Predict a field and its photon inventory from native source and capacity only."""
    if not 1 <= threads <= 32:
        raise ValueError("Expected 1 to 32 CPU threads")
    driver = import_module("." + MODELS[name], __package__)
    return driver.predict(
        model, s, c, None, None, redshift=redshift, box_len=box_len, threads=threads
    )


def _roundoff_ionized(field, capacity):
    # The stored teacher value is 1 - ions / capacity. This is exactly the
    # largest xHI obtainable from the next binary64 ion count below capacity.
    one_atom_ulp = 1.0 - np.nextafter(capacity, 0.0) / capacity
    return bool(np.all(field <= one_atom_ulp))


def _power(field, truth, c, box):
    spectrum = shell_spectra({"teacher": truth * c, "forecast": field * c}, box)
    width = spectrum["shell_width_cMpc_inv"]
    nyquist = spectrum["k_max_cMpc_inv"]
    b, t = (float(np.mean(a * c)) for a in (field, truth))
    bins = []
    passed = True
    reference_floor = _roundoff_ionized(truth, c)
    predicted_floor = _roundoff_ionized(field, c)
    for i, k in enumerate(spectrum["k_cMpc_inv"]):
        p, r = spectrum["Delta2_forecast"][i], spectrum["Delta2_teacher"][i]
        shell = np.floor(k / width + 0.5)
        if r == 0:
            raw, norm = None, None
            ok = p == 0
        else:
            raw = p / r - 1
            norm = (raw + 1) * (t / b) ** 2 - 1 if b > 0 and t > 0 else None
            ok = norm is not None and max(abs(norm), abs(raw)) <= POWER_TOL
        literal_ok = ok
        if reference_floor:
            ok = predicted_floor
        passed &= ok
        bins.append(
            {
                "k": k,
                "primary": bool(min((shell + 0.5) * width, nyquist) <= nyquist / 2),
                "modes": spectrum["modes"][i],
                "cross_correlation": spectrum["r_forecast"][i]
                if not reference_floor
                else None,
                "prediction_power": p,
                "reference_power": r,
                "signed_raw": None if reference_floor else raw,
                "signed_normalized": None if reference_floor else norm,
                "literal_signed_raw": raw,
                "literal_signed_normalized": norm,
                "literal_pass": bool(literal_ok),
                "pass": bool(ok),
            }
        )
    return {
        "bins": bins,
        "reference_within_one_ulp_of_ionized": reference_floor,
        "prediction_within_one_ulp_of_ionized": predicted_floor,
        "literal_pass": all(q["literal_pass"] for q in bins),
        "raw_max": max(
            (abs(q["signed_raw"]) for q in bins if q["signed_raw"] is not None),
            default=None,
        ),
        "normalized_max": max(
            (
                abs(q["signed_normalized"])
                for q in bins
                if q["signed_normalized"] is not None
            ),
            default=None,
        ),
        "primary_pass": all(q["pass"] for q in bins if q["primary"]),
        "pass": bool(passed and bins),
    }


def assess(field, fine, coarse, s, c, redshift, box_len, audit, reference_unabsorbed):
    """Score one coeval. The reference inventory is escaped plus pending photons."""
    field, fine, coarse, s, c = (
        np.asarray(q, dtype=np.float64) for q in (field, fine, coarse, s, c)
    )
    if (
        c.ndim != 3
        or len(set(c.shape)) != 1
        or not np.isfinite(c).all()
        or (c <= 0).any()
        or any(
            q.shape != c.shape or not np.isfinite(q).all()
            for q in (field, fine, coarse, s)
        )
        or (s < 0).any()
        or any((q < 0).any() or (q > 1).any() for q in (field, fine, coarse))
        or not np.isfinite(reference_unabsorbed)
        or reference_unabsorbed < 0
    ):
        raise ValueError("Expected finite, physically bounded and co-registered fields")
    atoms = float(c.sum(dtype=np.longdouble))
    emitted = float(s.sum(dtype=np.longdouble))
    reserve = float(audit["predicted_unabsorbed"])
    delta = field - fine
    absolute = np.abs(delta)
    peak = tuple(int(i) for i in np.unravel_index(absolute.argmax(), absolute.shape))
    mask = _mask_scores(field > 0.9, fine > 0.9, delta)
    islands = _islands(field > 0.9, fine > 0.9, coarse > 0.9)
    stable = islands["stable_teacher_islands"]
    recovered = islands["stable_teacher_islands_recovered"]
    false = islands["false_islands"]
    grid_ok = mask["tp"] >= GRID_TARGET * max(
        mask["tp"] + mask["fp"], mask["tp"] + mask["fn"]
    )
    q, t = reserve / atoms, reference_unabsorbed / atoms
    reserve_ok = (
        np.isfinite(q)
        and q >= 0
        and abs(q - t) <= max(RESERVE_RTOL * t, RESERVE_ATOL_PER_H)
    )
    cosmic = float((c * (1 - field)).sum(dtype=np.longdouble))
    pending_bound = TOLERANCE * min(emitted, atoms) / atoms
    balance = abs(emitted - cosmic - reserve)
    ledger = balance / emitted if emitted else balance / atoms
    power = _power(field, fine, c, box_len)
    literal_endpoint = bool(
        (np.any(field) == np.any(fine)) and (np.any(field < 1) == np.any(fine < 1))
    )
    endpoint = bool(
        (
            power["prediction_within_one_ulp_of_ionized"]
            == power["reference_within_one_ulp_of_ionized"]
        )
        and (np.any(field < 1) == np.any(fine < 1))
    )
    gates = {
        "global_mean": bool(
            abs(delta.mean()) <= 0.001 and abs(np.average(delta, weights=c)) <= 0.001
        ),
        "grid": bool(grid_ok),
        "objects": bool(recovered >= ISLAND_TARGET * stable and false == 0),
        "power": power["pass"],
        "reserve": bool(reserve_ok),
        "ledger": bool(ledger <= LEDGER_TOL),
        "endpoint": endpoint,
    }
    return {
        "redshift": redshift,
        "box_len": box_len,
        "mean_xhi": float(field.mean()),
        "reference_xhi": float(fine.mean()),
        "mass_xhi": float(np.average(field, weights=c)),
        "reference_mass_xhi": float(np.average(fine, weights=c)),
        "mae": float(absolute.mean()),
        "p99_abs_delta_xhi": float(np.quantile(absolute, 0.99)),
        "grids_abs_delta_gt_0p1": int(np.count_nonzero(absolute > 0.1)),
        "worst_grid": {
            "index": list(peak),
            "prediction": float(field[peak]),
            "reference": float(fine[peak]),
            "coarse_reference": float(coarse[peak]),
            "abs_delta": float(absolute[peak]),
        },
        "reference_max_xhi": float(fine.max()),
        "prediction_max_xhi": float(field.max()),
        "literal_endpoint_pass": literal_endpoint,
        "rmse": float(np.sqrt(np.mean(delta**2))),
        "mask": mask,
        "islands": islands,
        "power": power,
        "coarse_teacher_power": _power(coarse, fine, c, box_len),
        "coarse_teacher_mae": float(abs(coarse - fine).mean()),
        "gates": gates,
        "scientific_pass": all(gates.values()),
        "relative_photon_residual": ledger,
        "unabsorbed_per_H": q,
        "reference_unabsorbed_per_H": t,
        "reference_stopping_bound_on_pending_per_H": pending_bound,
        "escaped_interval_at_predicted_total_per_H": [max(0.0, q - pending_bound), q],
        "reserve_error_per_H": q - t,
        "reserve_relative_error": (q - t) / t if t > 0 else None,
    }


def response_check(name, model, s, c, *, redshift, box_len, threads=1):
    """Measure one-sided monotonicity and the contraction of a central fluence perturbation."""
    geo = {"redshift": redshift, "box_len": box_len, "threads": threads}
    fields = [
        predict_native(name, model, s * factor, c, **geo)[0]
        for factor in (0.999, 0.99999, 1.0, 1.00001, 1.001)
    ]
    return response_metrics(fields)


def response_metrics(fields):
    """Score the five ordered source-fluence perturbations on one native grid."""
    maximum = max(float((b - a).max()) for a, b in itertools.pairwise(fields))
    reversed_cells = np.logical_or.reduce(
        [b - a > MONOTONE_TOL for a, b in itertools.pairwise(fields)]
    )
    outer, inner = (
        float(abs(fields[hi] - fields[lo]).max()) for lo, hi in ((0, 4), (1, 3))
    )
    mono = maximum <= MONOTONE_TOL
    continuous = inner <= 0.1 * outer + MONOTONE_TOL
    return {
        "max_local_increase": max(0.0, maximum),
        "reversing_cells": int(reversed_cells.sum()),
        "max_delta_outer": outer,
        "max_delta_inner": inner,
        "monotone": bool(mono),
        "contracting": bool(continuous),
        "pass": bool(mono and continuous),
    }


def choose_validation(rows_by_candidate, transfer_rows=None):
    """Select on both validation populations, retaining priority for the native late fields."""
    if transfer_rows is not None and set(transfer_rows) != set(rows_by_candidate):
        raise ValueError("Validation and transfer candidates differ")

    def rank(name):
        rows = rows_by_candidate[name]
        transfer = [] if transfer_rows is None else transfer_rows[name]
        if not rows or (transfer_rows is not None and not transfer):
            raise ValueError("Empty validation split")

        def eligible(r):
            return r["scientific_pass"] and r.get("response", {}).get("pass", True)

        excess = []
        for r in (*rows, *transfer):
            p = r["power"]
            m = r["mask"]
            islands = r["islands"]
            e = [
                max(p["raw_max"] or 0, p["normalized_max"] or 0) / POWER_TOL,
                abs(r["reserve_error_per_H"])
                / max(
                    RESERVE_ATOL_PER_H, RESERVE_RTOL * r["reference_unabsorbed_per_H"]
                ),
                r["relative_photon_residual"] / LEDGER_TOL,
                (r.get("response", {}).get("max_local_increase", 0)) / MONOTONE_TOL,
                (islands["false_islands"] + 1 if islands["false_islands"] else 0),
            ]
            e.extend(
                (1 - frac) / (1 - GRID_TARGET)
                for frac in (
                    m["precision"],
                    m["recall"],
                    islands["stable_island_recall"],
                )
                if frac is not None
            )
            excess.extend(e)
        return (
            int(
                all(eligible(r) for r in rows)
                and all(eligible(r) for r in transfer)
                and float(np.median([r.get("relative_runtime", 1.0) for r in rows]))
                <= 1
            ),
            sum(eligible(r) for r in rows),
            sum(eligible(r) for r in transfer),
            sum(sum(r["gates"].values()) for r in rows),
            -max(excess),
            -float(np.mean([r["mae"] for r in rows])),
        )

    return max(rows_by_candidate, key=rank)
