"""Check the locked native forecast over a fixed-shape source fluence sequence."""

import argparse
import hashlib
from itertools import pairwise
from pathlib import Path
from time import perf_counter

import numpy as np

from research.pc_transfer_emulator.validated.run import archive

from . import island_monotone_surrogate as monotone
from . import island_multifidelity_data as data
from . import island_v3_pilot as pilot
from . import island_v3_study as study
from .final_teacher_check import _checksum, _digest
from .island_pilot import _draw


def _checkpoints(work, seed, s, c):
    records = []
    previous = None
    for dose in (*pilot.TRAINING_DOSES, 32):
        x, ledger = data.prefix(work, seed, dose, directions=1536)
        if ledger["source_sha256"] != _digest(s) or ledger[
            "capacity_sha256"
        ] != _digest(c):
            raise ValueError("Native fields do not match their signed checkpoint")
        records.append(
            {
                **ledger,
                "volume_xhi": float(x.mean()),
                "mass_xhi": float(np.average(x, weights=c)),
                "field_sha256": _digest(x),
                "max_xhi_increase_from_previous_saved_dose": None
                if previous is None
                else max(0.0, float((x - previous).max())),
            }
        )
        previous = x
    return records, previous


def _energies(reference):
    grid = np.linspace(0.01, 1.65, 95)
    if not grid[0] < reference < grid[-1]:
        raise ValueError(
            "The native endpoint must lie inside the specified development sweep"
        )
    closest = int(np.clip(np.argmin(abs(grid - reference)), 1, len(grid) - 2))
    grid[closest] = reference
    return grid, closest


def _per_seed(name, model, work, output, seed, threads):
    s, c = _draw(seed)
    records, reference = _checkpoints(work, seed, s, c)
    atoms = c.sum(dtype=np.longdouble)
    emitted = s.sum(dtype=np.longdouble)
    parent_energy = float(emitted / atoms)
    energies, anchor_index = _energies(parent_energy)
    geo = {**pilot.GEOMETRY, "threads": threads}
    start = perf_counter()
    cached = None
    if name == "monotone_surrogate":
        cached = monotone.prepare(
            model, s, c, max_source_scale=float(energies[-1] / parent_energy), **geo
        )
    preparation_seconds = perf_counter() - start
    previous = None
    previous_reserve = None
    worst = np.zeros_like(c)
    ending_step = np.full(c.shape, -1, dtype=np.int16)
    rows, checks = [], []
    anchor = {}
    for j, energy in enumerate(energies):
        scale = float(energy / parent_energy)
        start = perf_counter()
        if cached is None:
            x, audit = study.predict_native(name, model, s * scale, c, **geo)
        else:
            x, audit = monotone.from_prepared(cached, scale)
        seconds = perf_counter() - start
        r = audit["predicted_unabsorbed"]
        if (
            x.shape != c.shape
            or not np.isfinite(x).all()
            or x.min() < 0
            or x.max() > 1
            or not np.isfinite(r)
            or r < 0
        ):
            raise ValueError("Nonphysical native forecast during the fluence sweep")
        photons = (s * scale).sum(dtype=np.longdouble)
        absorbed = np.sum(c * (1 - x), dtype=np.longdouble)
        balance = float(abs(photons - absorbed - r) / photons)
        positive = None if previous is None else np.maximum(0.0, x - previous)
        if positive is not None:
            larger = positive > worst
            ending_step[larger] = j
            np.maximum(worst, positive, out=worst)
        decrease = None if previous_reserve is None else max(0.0, previous_reserve - r)
        row = {
            "step": j,
            "source_scale": scale,
            "emitted_per_H": float(photons / atoms),
            "volume_xhi": float(x.mean()),
            "mass_xhi": float(np.average(x, weights=c)),
            "absorbed_per_H": float(absorbed / atoms),
            "unabsorbed": r,
            "unabsorbed_per_H": float(r / atoms),
            "unabsorbed_decrease_per_H": None
            if decrease is None
            else float(decrease / atoms),
            "relative_photon_residual": balance,
            "audit_relative_residual": audit["relative_photon_residual"],
            "max_local_increase": None if positive is None else float(positive.max()),
            "reversing_cells": None
            if positive is None
            else int((positive > study.MONOTONE_TOL).sum()),
            "prediction_seconds": seconds,
        }
        rows.append(row)
        if j in (12, anchor_index, 62):
            independent, check = study.predict_native(name, model, s * scale, c, **geo)
            checks.append(
                {
                    "step": j,
                    "emitted_per_H": float(energy),
                    "max_abs_xhi_difference": float(np.max(abs(independent - x))),
                    "abs_unabsorbed_difference_per_H": float(
                        abs(r - check["predicted_unabsorbed"]) / atoms
                    ),
                    "native_relative_photon_residual": check[
                        "relative_photon_residual"
                    ],
                }
            )
        if j == anchor_index:
            difference = abs(x - reference)
            anchor = {
                "step": j,
                "mae": float(difference.mean()),
                "max_abs_delta_xhi": float(difference.max()),
                "volume_difference_pp": 100
                * (row["volume_xhi"] - records[-1]["volume_xhi"]),
                "mass_difference_pp": 100 * (row["mass_xhi"] - records[-1]["mass_xhi"]),
                "signed_unabsorbed_error_per_H": row["unabsorbed_per_H"]
                - records[-1]["unabsorbed_per_H"],
            }
        previous, previous_reserve = x, r
    path = output / f"fluence_reversals_seed{seed}.npz"
    archive(
        path,
        max_positive_xhi_step=worst,
        step_of_maximum=ending_step,
        emitted_per_H=energies,
    )
    return {
        "seed": seed,
        "mode": "prepared_source_shape"
        if cached is not None
        else "independent_native_forecasts",
        "source_sha256": _digest(s),
        "capacity_sha256": _digest(c),
        "parent_emitted_per_H": parent_energy,
        "native_geometry": list(c.shape),
        "curve_preparation_seconds": preparation_seconds,
        "steps": rows,
        "native_spot_checks": checks,
        "teacher_checkpoints": records,
        "matched_32_dose_endpoint": anchor,
        "max_reversal_by_voxel_file": path.name,
        "max_reversal_by_voxel_sha256": _digest(worst),
        "ending_step_by_voxel_sha256": _digest(ending_step),
        "max_local_increase": float(worst.max()),
        "voxels_reversing_at_any_step": int((worst > study.MONOTONE_TOL).sum()),
        "max_relative_photon_residual": max(
            row["relative_photon_residual"] for row in rows
        ),
        "max_unabsorbed_decrease_per_H": max(
            row["unabsorbed_decrease_per_H"] for row in rows[1:]
        ),
        "teacher_max_escaped_decrease_per_H": max(
            0.0,
            max(
                float((a["escaped"] - b["escaped"]) / atoms)
                for a, b in pairwise(records)
            ),
        ),
        "teacher_max_pending_decrease_per_H": max(
            0.0,
            max(
                float((a["pending"] - b["pending"]) / atoms)
                for a, b in pairwise(records)
            ),
        ),
    }


def run(work, bundle, output, threads=1):
    """Verify the forecast seal and evaluate the two prespecified validation sources."""
    if not 1 <= threads <= 32:
        raise ValueError("Expected 1 through 32 CPU threads")
    name, model = pilot.locked(bundle)
    results = [
        _per_seed(name, model, work, output, seed, threads) for seed in data.VALIDATION
    ]
    for row in results:
        row["checks_passed"] = bool(
            row["max_local_increase"] <= study.MONOTONE_TOL
            and row["max_unabsorbed_decrease_per_H"] <= study.MONOTONE_TOL
            and row["max_relative_photon_residual"] <= study.LEDGER_TOL
            and all(
                max(
                    check["max_abs_xhi_difference"],
                    check["abs_unabsorbed_difference_per_H"],
                )
                <= study.MONOTONE_TOL
                and check["native_relative_photon_residual"] <= study.LEDGER_TOL
                for check in row["native_spot_checks"]
            )
        )
    payload = {
        "all_checks_passed": all(row["checks_passed"] for row in results),
        "name": name,
        "model_sha256": _checksum(model),
        "forecast_file_sha256": hashlib.sha256(
            (bundle / "forecast.json").read_bytes()
        ).hexdigest(),
        "diagnostic_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "geometry": pilot.GEOMETRY,
        "validation_seeds": list(data.VALIDATION),
        "source_amplitudes": 95,
        "range_emitted_per_H": [0.01, 1.65],
        "monotonicity_tolerance": study.MONOTONE_TOL,
        "ledger_tolerance": study.LEDGER_TOL,
        "voxel_archive_units": "Increase in xHI between consecutive predictions. Index gives the ending step (zero-based), or -1 if no increase occurred.",
        "reserve_definition": "The native model predicts escaped plus pending photons jointly. Reservoir-specific diagnostics use the saved teacher ledger.",
        "reference_scope": "The 1536-direction teacher used 32 equal photon pulses at the native endpoint. Its saved doses 24, 28, 30 and 31 retain this parent pulse size. Only dose 32 matches an independent 32-pulse forecast at the same energy. Earlier checkpoints describe the parent run trajectory.",
        "seeds": results,
    }
    pilot._signed(output / "fluence_sweep.json", payload)
    return results


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--work",
        required=True,
        type=Path,
        help="authenticated 384/1536 teacher run directory",
    )
    cli.add_argument(
        "--bundle",
        required=True,
        type=Path,
        help="directory containing locked forecast.json and validation.json",
    )
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--threads", type=int, default=1)
    args = cli.parse_args()
    for row in run(args.work, args.bundle, args.output, args.threads):
        print(  # noqa: T201 - command-line validation report
            f"{row['seed']}  reversing grids {row['voxels_reversing_at_any_step']}  max ledger {row['max_relative_photon_residual']:.3g}  max unused/H decrease {row['max_unabsorbed_decrease_per_H']:.3g}"
        )
