"""Independently rebase neutral atom counts between finite-source-cube doses."""

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

from research.pc_analytic import solver
from research.pc_analytic.packed_reference import CAMPAIGN_NH, CAMPAIGN_SIGMA, TOLERANCE
from research.pc_transfer_emulator.validated.run import archive, write

from . import island_v3_epochs as epochs
from . import island_v3_pilot as pilot
from . import island_v3_study as study


def _restore(checkpoint, identity, capacity):
    with np.load(checkpoint, allow_pickle=False) as data:
        state = json.loads(str(data["state"]))
        remaining = data["remaining"]
    seal = state.pop("sha256")
    records = state["doses"]
    if (
        pilot._checksum(state) != seal
        or state["identity"] != identity
        or pilot._digest(remaining) != state["remaining_sha256"]
        or remaining.shape != capacity.shape
        or not np.isfinite(remaining).all()
        or np.any((remaining < 0) | (remaining > capacity))
        or len(records) > identity["doses"]
        or [r["dose"] for r in records] != list(range(1, len(records) + 1))
    ):
        raise ValueError(f"Changed neutral-inventory checkpoint {checkpoint}")
    escaped, pending, absorbed = map(np.longdouble, state["totals"])
    return remaining, escaped, pending, absorbed, records


def _save(checkpoint, identity, remaining, totals, records):
    state = {
        "identity": identity,
        "doses": records,
        "remaining_sha256": pilot._digest(remaining),
        "totals": [np.format_float_scientific(v, unique=True) for v in totals],
    }
    archive(
        checkpoint,
        remaining=remaining,
        state=json.dumps({**state, "sha256": pilot._checksum(state)}),
    )


def rebased(
    source,
    capacity,
    *,
    box,
    z,
    directions,
    periods,
    doses,
    threads,
    progress=False,
    checkpoint=None,
):
    """Reset the origin for accumulated ionized counts at the start of each dose.

    The characteristic absorption operator uses capacity minus ions. Starting
    the dose with capacity equal to the previous remaining atoms and zero ions
    therefore preserves its incident photons, opacity and shared inventory.
    Escaped and retained photons accumulate separately and never re-enter a dose.
    """
    source = np.asarray(source, dtype=np.float64)
    remaining = np.array(capacity, dtype=np.float64, copy=True)
    atoms = remaining.sum(dtype=np.longdouble)
    emitted = source.sum(dtype=np.longdouble)
    if doses <= 0 or doses & (doses - 1) or atoms <= 0:
        raise ValueError("Expected positive initial atom count and power-of-two doses")
    threshold = TOLERANCE * min(float(emitted), float(atoms)) / doses
    dose_source = source / doses
    escaped = np.longdouble(0)
    pending = np.longdouble(0)
    absorbed = np.longdouble(0)
    records = []
    if checkpoint is not None:
        identity = {
            "source": pilot._digest(source),
            "capacity": pilot._digest(remaining),
            "z": z,
            "box": box,
            "directions": directions,
            "periods": periods,
            "doses": doses,
            "absolute_tail_photons": threshold,
            "sigma": CAMPAIGN_SIGMA,
            "nH": CAMPAIGN_NH,
            "kernel": solver.build_identity(source_cube_periods=periods),
            "solver_sha256": hashlib.sha256(
                Path(solver.__file__).read_bytes()
            ).hexdigest(),
            "audit_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        }
        if checkpoint.is_file():
            remaining, escaped, pending, absorbed, records = _restore(
                checkpoint, identity, remaining
            )
    for i in range(len(records), doses):
        result = solver.solve(
            dose_source,
            remaining,
            box_len=box,
            redshift=z,
            nH_mean_comoving_cm3=CAMPAIGN_NH,
            sigma_cm2=CAMPAIGN_SIGMA,
            directions=directions,
            exposure_steps=1,
            boundary="source_periodic_cube",
            source_cube_periods=periods,
            threads=threads,
            max_sweeps=1000000,
            absolute_tail_photons=threshold,
        )
        audit = result["audit"]
        if (
            not audit["complete"]
            or not audit["ledger_passed"]
            or audit["unemitted_photons"] != 0
        ):
            raise RuntimeError(f"Incomplete rebased dose {i + 1}")
        lost_atoms = result["ionized"]
        absorbed += lost_atoms.sum(dtype=np.longdouble)
        remaining -= lost_atoms
        escaped += result["escaped"].sum(dtype=np.longdouble)
        pending += result["remaining_radiation"].sum(dtype=np.longdouble)
        record = {
            "dose": i + 1,
            "remaining_per_H": float(remaining.sum(dtype=np.longdouble) / atoms),
            "maximum_remaining_atoms": float(remaining.max()),
            "positive_neutral_cells": int(np.count_nonzero(remaining)),
            "escape_per_H": float(escaped / atoms),
            "pending_per_H": float(pending / atoms),
            "relative_dose_residual": float(audit["relative_photon_residual"]),
        }
        records.append(record)
        del result, lost_atoms
        if checkpoint is not None:
            _save(
                checkpoint, identity, remaining, (escaped, pending, absorbed), records
            )
        if progress:
            sys.stdout.write(json.dumps(record) + "\n")
            sys.stdout.flush()
    spatial_residual = (
        emitted - (atoms - remaining.sum(dtype=np.longdouble)) - escaped - pending
    )
    increment_residual = emitted - absorbed - escaped - pending
    return remaining, {
        "absolute_tail_photons": threshold,
        "escape_per_H": float(escaped / atoms),
        "pending_per_H": float(pending / atoms),
        "spatial_ledger_residual_per_H": float(spatial_residual / atoms),
        "increment_ledger_residual_per_H": float(increment_residual / atoms),
        "doses": records,
    }


def epoch_audit(raw_root, z, arm, directions, threads, locked_study=None):
    """Compare immutable labels with a separate reconstruction on the same input."""
    selected = None
    seed = epochs.DEVELOPMENT_SEED
    if locked_study is not None:
        if directions != 1536:
            raise ValueError(
                "The signed held-out study uses the 1536-direction reference"
            )
        selected, model = pilot.locked(locked_study)
        receipt = pilot._read(locked_study / "controlled_epochs.json")
        label = next(
            r for r in receipt["rows"] if r["redshift"] == z and r["arm"] == arm
        )
        if (
            receipt["selected"] != selected
            or receipt["coefficients_sha256"] != pilot._checksum(model)
            or receipt["seed"] != epochs.SEED
        ):
            raise ValueError("The signed endpoint and locked model differ")
        seed = epochs.SEED
    s, c, fine, coarse, _ = epochs.read(raw_root, z, arm, seed=seed)
    raw_xhi = fine if directions == 1536 else coarse
    folder = raw_root / f"z{z:g}_{arm}"
    raw_ledger = json.loads((folder / "ledger.json").read_text())[str(directions)]
    # epochs.read verified the checkpoint checksum, array digest and run identity.
    # Cross-check its fluxes against the independently written campaign summary.
    with np.load(
        folder / f"d{directions}" / "checkpoint.npz", allow_pickle=False
    ) as checkpoint:
        raw_state = json.loads(str(checkpoint["state"]))
        raw_ions = checkpoint["ions"]
    total_atoms = float(c.sum(dtype=np.longdouble))
    for inventory, per_atom in (
        ("escaped", "boundary_per_H"),
        ("pending", "pending_per_H"),
    ):
        if raw_state[inventory] / total_atoms != raw_ledger[per_atom]:
            raise ValueError("Reference flux summary differs from the dose checkpoint")
    remaining, audit = rebased(
        s,
        c,
        box=epochs.BOX,
        z=z,
        directions=directions,
        periods=8,
        doses=32,
        threads=threads,
        progress=True,
    )
    xhi = remaining / c
    report = {
        "seed": seed,
        "source_sha256": pilot._digest(s),
        "capacity_sha256": pilot._digest(c),
        "raw_xhi_sha256": pilot._digest(raw_xhi),
        "rebased_xhi_sha256": pilot._digest(xhi),
        "z": z,
        "arm": arm,
        "directions": directions,
        "raw": raw_ledger,
        "rebased": audit,
        "raw_cells_exactly_at_capacity": int(np.count_nonzero(raw_ions == c)),
        "raw_cells_at_first_float_below_capacity": int(
            np.count_nonzero(raw_ions == np.nextafter(c, 0.0))
        ),
        "raw_cells_below_first_float": int(
            np.count_nonzero(raw_ions < np.nextafter(c, 0.0))
        ),
        "raw_nonzero_cells": int(np.count_nonzero(raw_xhi)),
        "rebased_nonzero_cells": int(np.count_nonzero(xhi)),
        "raw_mean_xhi": float(raw_xhi.mean()),
        "rebased_mean_xhi": float(xhi.mean()),
        "raw_max_xhi": float(raw_xhi.max()),
        "rebased_max_xhi": float(xhi.max()),
        "max_abs_change_xhi": float(np.max(np.abs(raw_xhi - xhi))),
        "escape_change_per_H": audit["escape_per_H"] - raw_ledger["boundary_per_H"],
        "pending_change_per_H": audit["pending_per_H"] - raw_ledger["pending_per_H"],
    }
    if selected is not None:
        field, predicted = study.predict_native(
            selected, model, s, c, redshift=z, box_len=epochs.BOX, threads=threads
        )
        reference_reserve = (audit["escape_per_H"] + audit["pending_per_H"]) * float(
            c.sum(dtype=np.longdouble)
        )
        rescored = study.assess(
            field, xhi, coarse, s, c, z, epochs.BOX, predicted, reference_reserve
        )
        if label["prediction_max_xhi"] != float(field.max()) or label[
            "reference_max_xhi"
        ] != float(raw_xhi.max()):
            raise ValueError("Endpoint input or forecast differs from signed study")
        report["locked_forecast_sha256"] = pilot._checksum(
            pilot._read(locked_study / "forecast.json")
        )
        report["raw_study_receipt_sha256"] = pilot._checksum(receipt)
        report["raw_model_comparison"] = label
        report["rebased_model_comparison"] = rescored
    return report


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--raw-root", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--z", default=3.0, type=float)
    cli.add_argument("--arm", default="diffuse", choices=epochs.ARMS)
    cli.add_argument("--directions", default=1536, type=int, choices=(384, 1536))
    cli.add_argument("--threads", default=1, type=int)
    cli.add_argument(
        "--locked-study",
        type=Path,
        help="Evaluate the completed held-out cohort instead of the development seed",
    )
    args = cli.parse_args()
    if args.output.resolve().is_relative_to(args.raw_root.resolve()) or (
        args.locked_study
        and args.output.resolve().is_relative_to(args.locked_study.resolve())
    ):
        cli.error(
            "Choose an audit output outside the original label and signed study directories"
        )
    report = epoch_audit(
        args.raw_root,
        args.z,
        args.arm,
        args.directions,
        args.threads,
        args.locked_study,
    )
    write(args.output, {**report, "sha256": pilot._checksum(report)})
