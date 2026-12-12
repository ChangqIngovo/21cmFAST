"""Reproduce the development-only ordered-dose pilot with native 8³ and 16³ fields.

Run list, prepare, fit, freeze, then score. Use one BLAS thread for reproducibility.
The reference root contains one directory per panel, prepared independently by
island_distilled_score. No Gadi jobs or production checkpoints are used.
"""

import argparse
import csv
import fcntl
import json
import sys
from pathlib import Path

import numpy as np

from research.pc_transfer_emulator.validated.run import archive, write

from . import island_distilled_emulator as emulator
from . import island_distilled_field as field
from . import island_distilled_score as scoring
from . import island_latent_trajectory as trajectory
from . import island_learned_inventory as inventory
from . import island_pilot
from . import island_trajectory_data as labels
from . import island_v3_epochs as epochs

PANELS = ("structure", "endpoints", "blind", "epochs", "confirmation")
VARIANTS = ("legacy", "continuous")


def _cases(pairs, larger):
    cases = [
        (seed, arm, z, energy, directions)
        for seed, z, energy, directions in pairs
        for arm in epochs.ARMS
    ]
    cases.extend((seed, "N16", 6.5, 0.87, 384) for seed in larger)
    return dict(
        sorted(
            (f"{seed}_{arm}_z{z:g}_E{e:g}_d{q}_p8", (seed, arm, z, e, q))
            for seed, arm, z, e, q in cases
        )
    )


TRAIN = _cases(
    [
        (96514031, 6.5, 0.90, 1536),
        (96514035, 6.5, 1.04, 384),
        (96514039, 6.5, 0.84, 384),
        (96514043, 6.5, 1.005, 384),
        (96514047, 6.5, 0.90, 384),
        (96514051, 6.5, 1.04, 384),
        (96514101, 6.5, 1.035, 384),
        (96514101, 6.5, 1.04, 384),
        (96514105, 6.5, 1.01, 384),
        (96514109, 5.0, 1.10, 384),
        (96514113, 6.5, 1.01, 384),
        (96514117, 5.0, 1.10, 384),
        (96514121, 6.5, 1.035, 384),
        (96514121, 6.5, 1.04, 384),
    ],
    (97842001, 97842038, 97842112),
)
CALIBRATION = _cases(
    [(96514083, 6.5, 0.97, 384), (96514087, 6.5, 0.92, 384)], (97842149,)
)
EXTRA = _cases(
    [
        (96514055, 6.5, 0.88, 384),
        (96514059, 7.0, 0.72, 384),
        (96514063, 5.0, 1.12, 384),
        (96514067, 12.0, 0.18, 384),
        (96514071, 9.0, 0.45, 384),
        (96514075, 6.5, 1.006, 384),
        (96514079, 6.5, 1.01, 384),
        *(
            (96514201 + 4 * i, 6.5, e, 384)
            for i, e in enumerate((1.014, 1.018, 1.02, 1.02, 1.02, 1.02, 1.023, 1.027))
        ),
    ],
    (97842075,),
)
SPLITS = {"train": TRAIN, "calibration": CALIBRATION, "extra": EXTRA}
SEEDS = sorted({case[0] for case in TRAIN.values()})


def _inputs(case):
    seed, arm, z, energy, _ = case
    s, c = (
        island_pilot._draw(seed)
        if arm == "N16"
        else epochs.native(
            z, arm, seed, yield_per_h=energy if z not in dict(epochs.EPOCHS) else None
        )
    )
    return s * (energy * c.sum() / s.sum()), c


def _read(path, case):
    row = labels.read_trajectory(path)
    seed, arm, z, _, q = case
    s, c = _inputs(case)
    if (
        (row["seed"], row["arm"], row["redshift"], row["directions"])
        != (seed, arm, z, q)
        or row["box_len"] != 2.0 * len(c)
        or row["periods"] != 8
        or row["fidelity"] != "native_finite_pulse"
        or not np.array_equal(row["stages"], labels.STAGES)
        or not np.array_equal(row["s"], s)
        or not np.array_equal(row["c"], c)
    ):
        raise ValueError(f"Unexpected pilot trajectory: {path}")
    return row


def _prepare(root, name, case, threads):
    path = root / "records" / f"{name}.npz"
    work = root / "raw" / name
    work.mkdir(parents=True, exist_ok=True)
    with (work / "publish.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not path.exists():
            s, c = _inputs(case)
            seed, arm, z, _, q = case
            row = labels.native_trajectory(
                s,
                c,
                redshift=z,
                box_len=2.0 * len(c),
                work=work,
                periods=8,
                directions=q,
                threads=threads,
            )
            archive(path, seed=seed, arm=arm, **row)
        _read(path, case)


def _parent(rows, checkpoint, group=TRAIN):
    seeds = sorted({case[0] for case in group.values()})
    provenance = {
        "files": [f"{name}.npz" for name in group],
        "training_seeds": seeds,
        "field_stages": list(labels.STAGES[1:]),
        "inventory_stages": "all k>0",
        "fidelity": "native_finite_pulse",
    }
    if checkpoint is not None:
        model = emulator.load(checkpoint)
        if (
            model["training"] != provenance
            or model["field_name"] != "distilled"
            or model["field"]["steps"] != 18000
            or any(model[k]["training_seeds"] != seeds for k in ("field", "inventory"))
        ):
            raise ValueError("Expected the registered 18k-step pilot parent")
        return model
    samples, ledgers = [], []
    for row in rows:
        seed, c = row["seed"], row["c"]
        z, box = row["redshift"], row["box_len"]
        for i, dose in enumerate(labels.STAGES[1:], 1):
            s = row["s"] * (dose / 32)
            x = row["xhi_stages"][i]
            samples.append((seed, s, c, x, z, box, 8))
            ledgers.append(
                {
                    "seed": seed,
                    "s": s,
                    "c": c,
                    "xhi": x,
                    "redshift": z,
                    "box_len": box,
                    "periods": 8,
                    "doses": dose,
                    "unabsorbed_per_H": float(row["unabsorbed_per_H"][i]),
                }
            )
    return emulator.package_model(
        field.fit(samples, training_seeds=seeds, steps=18000),
        inventory.fit(ledgers, training_seeds=seeds),
        training=provenance,
    )


def _fit(data, output, checkpoint, *, extended=False):
    training = dict(sorted((TRAIN | EXTRA).items())) if extended else TRAIN
    seeds = sorted({case[0] for case in training.values()})
    output.mkdir(parents=True, exist_ok=True)
    for name in ("parent", *VARIANTS, *(f"{v}_pre" for v in VARIANTS)):
        path = output / f"{name}.json"
        if path.exists():
            raise FileExistsError(path)
    train, calibration = [
        [_read(data / "records" / f"{name}.npz", case) for name, case in group.items()]
        for group in (training, CALIBRATION)
    ]
    parent = _parent(train, checkpoint, training)
    emulator.save(output / "parent.json", parent)
    for variant in VARIANTS:
        model = trajectory.fit(
            parent,
            train,
            training_seeds=seeds,
            epochs=40,
            directional=True,
            continuous=variant == "continuous",
        )
        trajectory.save(output / f"{variant}_pre.json", model)
        trajectory.save(
            output / f"{variant}.json", trajectory.calibrate(model, calibration)
        )


def _evaluate(args):
    out = args.output
    for variant in args.variant or VARIANTS:
        model = trajectory.load(out / f"{variant}.json")
        for panel in args.panel or PANELS:
            if args.action == "freeze":
                folder = scoring._forecast(
                    out, model, panel=panel, predictor=trajectory
                )
                path = folder / "forecast.json"
            else:
                receipt = out / panel / model["sha256"] / "forecast.json"
                record = scoring._receipt(receipt)
                if (
                    record["panel"] != panel
                    or record["model_sha256"] != model["sha256"]
                ):
                    raise ValueError("Unexpected forecast receipt")
                path = out / f"{panel}_{variant}.json"
                if path.exists():
                    raise FileExistsError(path)
                write(path, scoring._score(args.references / panel, receipt))
            print(path)  # noqa: T201


def _panel_rows(root: Path, variant: str, panel: str, model: dict):
    """Check receipt identity before exporting per-field release diagnostics."""
    data = json.loads((root / f"{panel}_{variant}.json").read_text())
    forecast = scoring._receipt(root / panel / model["sha256"] / "forecast.json")
    if (
        data["forecast_checksum"] != forecast["checksum"]
        or data["model_sha256"] != model["sha256"]
        or data["panel"] != panel
        or forecast["model_sha256"] != model["sha256"]
        or data["fields"].keys() != scoring._cases(panel).keys()
    ):
        raise ValueError("Unmatched pilot panel or weights")
    for name, case in scoring._cases(panel).items():
        row = data["fields"][name]
        islands, mask, resp = row["islands"], row["mask"], row["response"]
        powers = row["power"]
        primary = [b for b in powers["bins"] if b["primary"]]
        raw = [abs(b["signed_raw"]) for b in primary if b["signed_raw"] is not None]
        norm = [
            abs(b["signed_normalized"])
            for b in primary
            if b["signed_normalized"] is not None
        ]
        m, t = row["mass_xhi"], row["reference_mass_xhi"]
        floor = powers["reference_within_one_ulp_of_ionized"]
        # All primary shells in these panels are measurable away from the endpoint.
        pair = data["paired_source_placement"].get(name)
        yield {
            "model": variant,
            "panel": panel,
            "case": name,
            "seed": case[0],
            "arm": case[1],
            "z": case[2],
            "photons_per_H": case[3],
            "mean_xhi": row["mean_xhi"],
            "reference_mean": row["reference_xhi"],
            "mass_xhi": m,
            "reference_mass": t,
            "mae": row["mae"],
            "tp": mask["tp"],
            "fp": mask["fp"],
            "fn": mask["fn"],
            "stable_islands": islands["stable_teacher_islands"],
            "recovered": islands["stable_teacher_islands_recovered"],
            "false_islands": islands["false_islands"],
            "reversing_cells": resp["reversing_cells"],
            "response_pass": resp["pass"],
            "reserve_error_per_H": row["reserve_error_per_H"],
            "relative_ledger_error": row["relative_photon_residual"],
            "max_primary_raw_error": max(raw, default=None),
            "max_primary_normalized_error": max(norm, default=None),
            "primary_pass": None if floor else powers["primary_pass"],
            "joint_error_lower_bound": None
            if floor
            else abs(m * m - t * t) / (m * m + t * t),
            "reference_floor": floor,
            "coarse_primary_pass": None
            if floor
            else row["coarse_teacher_power"]["primary_pass"],
            "combined_field_pass": row["scientific_pass"] and resp["pass"],
            "paired_volume_error_pp": pair["volume"]["error_pp"] if pair else None,
            "paired_mass_error_pp": pair["mass"]["error_pp"] if pair else None,
            "failed_checks": ",".join(k for k, v in row["gates"].items() if not v),
            "model_sha256": model["sha256"],
            "forecast_checksum": forecast["checksum"],
        }


def _export(root: Path):
    """Export only complete paired forecasts that share the same CNN and inventory."""
    models = {key: trajectory.load(root / f"{key}.json") for key in VARIANTS}
    if len({m["parent"]["sha256"] for m in models.values()}) != 1:
        raise ValueError("The paired pilot requires one shared parent")
    rows = [
        r
        for variant, model in models.items()
        for panel in PANELS
        for r in _panel_rows(root, variant, panel, model)
    ]
    writer = csv.DictWriter(sys.stdout, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)


def main(argv=None):
    """Generate native labels, fit the two small-box models, or compare frozen fields."""
    cal = {case[0] for case in CALIBRATION.values()}
    held = {case[0] for p in PANELS for case in scoring._cases(p).values()}
    available = set(SEEDS) | {r[0] for r in EXTRA.values()}
    if cal.intersection(available) or held.intersection(cal.union(available)):
        raise ValueError("Pilot training, calibration and evaluation seeds must differ")
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    listing = sub.add_parser("list")
    prepare = sub.add_parser("prepare")
    for command in (listing, prepare):
        command.add_argument("--split", choices=tuple(SPLITS))
    prepare.add_argument("--case", action="append", help="Repeat identifiers from list")
    prepare.add_argument("--data", type=Path, required=True)
    prepare.add_argument("--threads", type=int, choices=range(1, 33), default=1)
    fit = sub.add_parser("fit")
    fit.add_argument(
        "--extended", action="store_true", help="Include the extra training cohort"
    )
    fit.add_argument("--data", type=Path, required=True)
    fit.add_argument("--output", type=Path, required=True)
    fit.add_argument("--parent", type=Path, help="Reuse a registered 18k-step parent")
    freeze, score = sub.add_parser("freeze"), sub.add_parser("score")
    for command in (freeze, score):
        command.add_argument("--output", type=Path, required=True)
        command.add_argument("--panel", choices=PANELS, action="append")
        command.add_argument("--variant", choices=VARIANTS, action="append")
    score.add_argument("--references", type=Path, required=True)
    sub.add_parser("export").add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.action == "export":
        return _export(args.output)
    if args.action in ("list", "prepare"):
        cases = SPLITS[args.split] if args.split else TRAIN | CALIBRATION
        if args.action == "list":
            print(*cases, sep="\n")  # noqa: T201
            return
        selected = args.case or cases
        if unknown := set(selected).difference(cases):
            parser.error(f"Unregistered case(s) for this split: {sorted(unknown)}")
        for name in selected:
            _prepare(args.data, name, cases[name], args.threads)
    elif args.action == "fit":
        _fit(args.data, args.output, args.parent, extended=args.extended)
    else:
        _evaluate(args)


if __name__ == "__main__":
    main()
