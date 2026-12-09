"""Audit near-ionized Gadi endpoints without altering raw V3 scores or checkpoints."""

import argparse
import fcntl
import json
import sys
from pathlib import Path

import numpy as np

from research.pc_transfer_emulator.validated.run import write

from . import island_v3_gadi_data as data
from . import island_v3_gadi_score as scorer
from . import island_v3_pilot as pilot
from . import island_v3_study as study
from . import neutral_inventory_audit as audit

# This bound selects expensive recalculations. All scores use the original gates.
RECOMPUTE_MAX_XHI = 8 * np.finfo(np.float64).eps


def _eligible(scores):
    if not scores or all(scores["gates"][key] for key in ("power", "endpoint")):
        return False
    maxima = np.asarray([scores["prediction_max_xhi"], scores["reference_max_xhi"]])
    return bool(np.all((maxima >= 0) & (maxima <= RECOMPUTE_MAX_XHI)))


def _load_selection(work):
    selection = data.read_result(work / "selection.json")
    if (
        selection["schema"] != "island-fluence-v3-gadi"
        or selection["source_sha256"] != pilot._sources()
    ):
        raise ValueError("Scoring and model sources differ from the signed selection")
    return pilot._checksum(selection)


def _candidates(work, selection_hash):
    for path in sorted(work.glob("score_seed*_z*.json")):
        signed = data.read_result(path)
        if signed["scope"] != "score":
            raise ValueError(f"Expected a coeval with reference fields: {path}")
        seed, z = signed["seed"], signed["z"]
        for arm, row in signed["arms"].items():
            if (row["seed"], row["z"], row["slope"], row["selection_sha256"]) != (
                seed,
                z,
                arm,
                selection_hash,
            ):
                raise ValueError(f"Changed identity in {path}")
            if _eligible(row.get("score")):
                yield (seed, z, arm), signed


def _compact(scored):
    return {
        k: scored[k]
        for k in (
            "gates",
            "literal_endpoint_pass",
            "mae",
            "prediction_max_xhi",
            "reference_max_xhi",
            "power",
        )
    }


def _reference_flux(study_root, work, seed, z, arm):
    """Read the boundary and in-flight inventories of the verified original reference."""
    if seed in data.SPLITS["blind"]:
        folder = study_root / data.prior.prospective_name(seed, arm, 1536)
        with np.load(folder / "checkpoint.npz", allow_pickle=False) as checkpoint:
            row = json.loads(str(checkpoint["state"]))
    else:
        folder = work / data.reference_case(seed, z, arm, 1536)
        row = data.read_result(folder / "result.json")
    return row["escaped"], row["pending"]


def _run(study_root, work, key, dest, signed, threads):
    seed, z, arm = key
    row = signed["arms"][arm]
    raw_score = row["score"]
    identity = {
        "seed": seed,
        "redshift": z,
        "slope": arm,
        "signed_raw_score_sha256": pilot._checksum(signed),
        "selection_sha256": row["selection_sha256"],
        "native_sha256": row["native_sha256"],
        "ic_sha256": row["ic_sha256"],
        "box_cMpc": 256.0,
        "periods": 8,
        "directions": 1536,
        "doses": 32,
    }
    finish = dest / "result.json"
    if finish.is_file():
        if data.read_result(finish)["identity"] != identity:
            raise ValueError(f"Existing independent audit differs at {dest}")
        return
    fields, forecast, inventory, forecast_row = scorer._forecast(
        study_root, work, seed, z, arm, threads
    )
    if forecast is None or any(
        forecast_row[k] != row[k]
        for k in ("native_sha256", "ic_sha256", "selection_sha256")
    ):
        raise ValueError("Forecast identity differs from the signed coeval")
    s, c = fields["s"], fields["c"]
    ref_args = (fields, row["native_sha256"], row["ic_sha256"])
    fine, raw_reserve = data.reference(study_root, work, seed, z, arm, 1536, *ref_args)
    coarse, _ = data.reference(study_root, work, seed, z, arm, 384, *ref_args)
    raw_escaped, raw_pending = _reference_flux(study_root, work, seed, z, arm)
    atoms = float(c.sum(dtype=np.longdouble))
    if raw_escaped + raw_pending != raw_reserve:
        raise ValueError(
            "Original escaped and pending budgets disagree with the verified reference"
        )
    raw = study.assess(forecast, fine, coarse, s, c, z, 256.0, inventory, raw_reserve)
    if _compact(raw_score) != _compact(raw):
        raise ValueError(
            "Replay differs from the signed coeval's forecast or reference"
        )
    h, measured = audit.rebased(
        s,
        c,
        box=256.0,
        z=z,
        directions=1536,
        periods=8,
        doses=32,
        threads=threads,
        progress=True,
        checkpoint=dest / "remaining_dose.npz",
    )
    new_xhi = h / c
    rescaled_reserve = (measured["escape_per_H"] + measured["pending_per_H"]) * float(
        c.sum(dtype=np.longdouble)
    )
    new = study.assess(
        forecast, new_xhi, coarse, s, c, z, 256.0, inventory, rescaled_reserve
    )
    denominator = float(s.sum(dtype=np.longdouble) / c.sum(dtype=np.longdouble))
    residuals = max(
        abs(measured[k])
        for k in ("spatial_ledger_residual_per_H", "increment_ledger_residual_per_H")
    )
    ledger_pass = residuals <= 2e-10 * denominator
    resolved = bool(
        ledger_pass
        and new["gates"]["endpoint"]
        and new["gates"]["power"]
        and new["power"]["reference_within_one_ulp_of_ionized"]
        and new["power"]["prediction_within_one_ulp_of_ionized"]
    )
    write(
        finish,
        data.signed(
            {
                "identity": identity,
                "raw_model_comparison": _compact(raw_score),
                "rebased_model_comparison": _compact(new),
                "rebased_reference_ledger": measured,
                "raw_escaped_per_H": raw_escaped / atoms,
                "raw_pending_per_H": raw_pending / atoms,
                "independent_ledger_pass": ledger_pass,
                "endpoint_and_power_resolved": resolved,
                "raw_reference_xhi_sha256": pilot._digest(fine),
                "rebased_reference_xhi_sha256": pilot._digest(new_xhi),
                "rebased_positive_cells": int(np.count_nonzero(new_xhi)),
                "raw_unabsorbed_per_H": float(raw_reserve / c.sum(dtype=np.longdouble)),
                "rebased_mean_xhi": float(new_xhi.mean()),
            }
        ),
    )


def main():
    """List eligible signed coevals or resume one outside every original result tree."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("list", "run"))
    cli.add_argument("--study", required=True, type=Path)
    cli.add_argument("--work", required=True, type=Path)
    cli.add_argument("--seed", type=int)
    cli.add_argument("--z", type=float)
    cli.add_argument("--arm", choices=data.ARMS)
    cli.add_argument("--output", type=Path)
    cli.add_argument("--threads", default=1, type=int)
    args = cli.parse_args()
    if not (args.work / "selection.json").is_file() and args.action == "list":
        return
    cases = _candidates(args.work, _load_selection(args.work))
    if args.action == "list":
        for (seed, z, arm), _ in cases:
            sys.stdout.write(f"{seed} {z:g} {arm}\n")
        return
    if None in (args.seed, args.z, args.arm, args.output) or args.threads < 1:
        cli.error(
            "run requires a seed, redshift, arm, output directory and positive thread count"
        )
    dest = args.output.resolve()
    if any(
        dest.is_relative_to(root.resolve()) or root.resolve().is_relative_to(dest)
        for root in (args.work, args.study)
    ):
        cli.error(
            "The independent audit requires a directory separate from the signed study and original Gadi fields"
        )
    key = args.seed, args.z, args.arm
    signed = next((receipt for case, receipt in cases if case == key), None)
    if signed is None:
        cli.error(f"No eligible signed raw result for {key}")
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / "audit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        _run(args.study, args.work, key, dest, signed, args.threads)


if __name__ == "__main__":
    main()
