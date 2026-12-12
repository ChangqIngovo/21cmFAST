"""Train, freeze and score the paired small-box geometry experiment."""

import argparse
import csv
from pathlib import Path
from statistics import mean

import numpy as np

from research.pc_transfer_emulator.validated.run import write

from . import island_conditional_inventory as reserve
from . import island_distilled_emulator as base
from . import island_distilled_score as scoring
from . import island_geometry_data as cohort
from . import island_geometry_model as geometry
from . import island_history_steps as history
from . import island_latent_trajectory as decoder
from . import island_ordered_pilot as pilot
from . import island_projected_training as training
from . import island_v3_epochs as epochs

PANELS = (*pilot.PANELS, "prospective_v2", "history_v2")
MODELS = ("continuous", "geometry")
CONTROL = "162e879ee178a397c5ccc01f0f7b630ef628fe7b36ff1c3cb185935e2f9391ba"
PRIOR = dict(sorted((pilot.TRAIN | pilot.EXTRA).items()))


def _rows(root, cases):
    return [
        pilot._read(root / "records" / (name + ".npz"), case)
        for name, case in sorted(cases.items())
    ]


def _seeds(rows):
    return sorted({r["seed"] for r in rows})


def _inventory(rows):
    for row in rows:
        attrs = {
            k: row[k]
            for k in ("seed", "c", "redshift", "box_len", "periods", "directions")
        }
        for k, field, q in zip(
            row["stages"], row["xhi_stages"], row["unabsorbed_per_H"], strict=True
        ):
            if k:
                yield {
                    **attrs,
                    "s": row["s"] * (k / 32),
                    "doses": int(k),
                    "xhi": field,
                    "unabsorbed_per_H": float(q),
                }


def _validate(model):
    held = {case[0] for panel in PANELS for case in scoring._cases(panel).values()}
    train = set(model["training_seeds"])
    calibration = set(model.get("spectral_training_seeds", ()))
    if train & calibration or held & (train | calibration):
        raise ValueError("Evaluation, training and calibration ICs overlap")
    if "geometry" not in model:
        if (
            train != {case[0] for case in PRIOR.values()}
            or calibration != {case[0] for case in pilot.CALIBRATION.values()}
            or model["parent"]["field"]["steps"] != 18000
            or not model.get("continuous")
            or model.get("decoder") != "ordered-dose-v1"
        ):
            raise ValueError("Expected the original ordered pilot checkpoint")
    elif train != {case[0] for case in (PRIOR | cohort.TRAIN).values()}:
        raise ValueError("Candidate does not belong to this paired study")


def _initial_field(control, initial, coarse):
    rows = initial + coarse
    return training.refine(
        control["parent"]["field"],
        list(training.examples(rows)),
        training_seeds=_seeds(rows),
        steps=20000,
        spectral_weight=0.016,
        rate=0.0012,
        seed=91833,
    )


def _fit(control, initial, coarse, fine):
    _validate(control)
    first = _initial_field(control, initial, coarse)
    return _finish(control, initial, first, fine)


def _finish(control, initial, first, fine):
    data = list(training.examples(fine))
    field = training.refine(
        first,
        data,
        training_seeds=sorted(set(first["training_seeds"]) | set(_seeds(fine))),
        steps=2000,
        spectral_weight=0.016,
        rate=0.0004,
        seed=91834,
    )
    ledger_rows = initial + fine
    original = control["parent"]
    head = reserve.fit(
        _inventory(ledger_rows),
        training_seeds=_seeds(ledger_rows),
        field_model=original["field"],
        directions=1536,
    )
    if not head.get("conditional"):
        raise ValueError("Missing late conditional inventory training support")
    parent = base.package_model(
        original["field"],
        head,
        training={**original["training"], "inventory_seeds": head["training_seeds"]},
    )
    model = geometry.package(
        control,
        {"fields": [first, field]},
        parent=parent,
    )
    _validate(model)
    return model


def _paired(out):
    models = {name: decoder.load(out / (name + ".json")) for name in MODELS}
    for model in models.values():
        _validate(model)
    if (
        models["geometry"].get("geometry", {}).get("control_sha256")
        != models["continuous"]["sha256"]
    ):
        raise ValueError("A distinct candidate is required")
    return models


def _summary(records):
    fields = [row for record in records for row in record["fields"].values()]
    pairs = [
        p for record in records for p in record["paired_source_placement"].values()
    ]
    active = [
        row for row in fields if not row["power"]["reference_within_one_ulp_of_ionized"]
    ]
    gates = {g: sum(row["gates"][g] for row in fields) for g in fields[0]["gates"]}
    return {
        "fields": len(fields),
        "mean_MAE": mean(row["mae"] for row in fields),
        "active_mean_MAE": mean(row["mae"] for row in active) if active else None,
        "mean_abs_mass_error": mean(
            abs(row["mass_xhi"] - row["reference_mass_xhi"]) for row in fields
        ),
        "max_abs_mass_error": max(
            abs(row["mass_xhi"] - row["reference_mass_xhi"]) for row in fields
        ),
        "mean_abs_reserve_error_per_H": mean(
            abs(row["reserve_error_per_H"]) for row in fields
        ),
        "max_relative_ledger": max(row["relative_photon_residual"] for row in fields),
        "mask": {k: sum(row["mask"][k] for row in fields) for k in ("tp", "fp", "fn")},
        "islands": {
            k: sum(row["islands"][k] for row in fields)
            for k in (
                "stable_teacher_islands",
                "stable_teacher_islands_recovered",
                "false_islands",
            )
        },
        "primary_measurable": len(active),
        "primary_passed": sum(row["power"]["primary_pass"] for row in active),
        "fine_vs_coarse_primary_passed": sum(
            row["coarse_teacher_power"]["primary_pass"] for row in active
        ),
        "all_shells_measurable_passed": sum(row["power"]["pass"] for row in active),
        "passed": gates,
        "monotone_and_continuous": sum(row["response"]["pass"] for row in fields),
        "local_reversals": sum(row["response"]["reversing_cells"] for row in fields),
        "joint": sum(
            row["scientific_pass"] and row["response"]["pass"] for row in fields
        ),
        "placement_pairs": len(pairs),
        "placement_passed": sum(p["pass"] for p in pairs),
        "max_placement_error_pp": max(
            (abs(p[k]["error_pp"]) for p in pairs for k in ("volume", "mass")),
            default=None,
        ),
        "all_pass": all(record["all_pass"] for record in records),
    }


def _groups(results):
    groups = {"development": pilot.PANELS, "independent": PANELS[-2:], "all": PANELS}
    groups.update({k: (k,) for k in PANELS})
    return {
        label: {
            model: _summary([results[model, p] for p in panels]) for model in MODELS
        }
        for label, panels in groups.items()
    }


def _steps(fields):
    runs = []
    cases = scoring.HISTORY_CASES
    for seed in sorted({case[0] for case in cases.values()}):
        rows = [
            (z, arm, fields[name])
            for name, (key, arm, z, _) in cases.items()
            if key == seed
        ]
        r = history.changes(rows, dict(epochs.EPOCHS), epochs.ARMS)
        if not r["complete"]:
            raise ValueError("Missing controlled coeval")
        runs.extend(r["steps"])
    return {
        "pairs": len(runs),
        "max_abs_step_error": {
            k: max(abs(q[k]["error"]) for q in runs)
            for k in ("volume_xhi_pp", "mass_xhi_pp", "unabsorbed_per_H")
        },
    }


def stress(model):
    """Sweep eight new source geometries without reading reference fields."""
    scales = np.unique(
        np.r_[
            np.arange(0.0, 1.2, 0.01),
            1.016,
            1.017,
            1.022,
            1.024,
            1.026,
            1.029,
            1.032,
            1.035,
            1.04,
            1.07,
            2.0,
            2.3,
        ]
    )
    reports = []
    for index in range(8):
        seed = 169805283 + 7 * index
        arm = ("dense", "diffuse")[index % 2]
        s, c = epochs.native(6.5, arm, seed)
        s = s * (c.sum() / s.sum())
        budgets, fields = [], []
        residual = bound = 0.0
        forecasts = decoder.predict_scales(
            model, s, c, scales, redshift=6.5, box_len=16
        )
        for e, (x, info) in zip(scales, forecasts, strict=True):
            if not np.isfinite(x).all() or np.min(x) < 0 or np.max(x) > 1:
                raise ValueError("Unphysical prediction")
            budgets.append(info["unabsorbed_per_H"])
            fields.append(x)
            bound = max(
                bound, float(np.max(x - decoder.local_bound(s * e, c, 6.5, 16)))
            )
            residual = max(residual, info["relative_photon_residual"])
        delta = np.diff(np.stack(fields), axis=0)
        reports.append(
            {
                "seed": seed,
                "arm": arm,
                "queries": len(fields),
                "max_ledger": residual,
                "max_bound_excess": bound,
                "reversals_gt_1e-9": int(np.count_nonzero(delta > 1e-9)),
                "max_local_increase": max(0.0, float(delta.max())),
                "min_reserve_change": float(np.diff(budgets).min()),
                "min_absorption_change": float(np.diff(scales - budgets).min()),
            }
        )
    return reports


def _score(out, refs, models):
    # Check every forecast and the complete split before opening any reference.
    receipts = {}
    for name, model in models.items():
        for panel in PANELS:
            path = out / panel / model["sha256"] / "forecast.json"
            info = scoring._receipt(path)
            if (
                info["panel"] != panel
                or info["model_sha256"] != model["sha256"]
                or info["runtime_sources"] != scoring._implementation(model, decoder)
            ):
                raise ValueError("Mismatched model, panel or inference code")
            receipts[name, panel] = path
    results = {}
    for (name, panel), path in receipts.items():
        record = scoring._score(refs / panel, path)
        results[name, panel] = record
        write(out / f"{panel}_{name}.json", record)
    summary = _groups(results)
    summary["adjacent_history"] = {
        name: _steps(results[name, "history_v2"]["fields"]) for name in models
    }
    summary["models"] = {name: model["sha256"] for name, model in models.items()}
    summary["reproduced_original_control"] = models["continuous"]["sha256"] == CONTROL
    write(out / "ISLAND_GEOMETRY_SUMMARY.json", summary)
    rows = [
        r
        for name, model in models.items()
        for panel in PANELS
        for r in pilot._panel_rows(out, name, panel, model)
    ]
    with (out / "ISLAND_GEOMETRY_PILOT.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    """Fit on native prefixes, freeze both models on all inputs, then score pairs."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    fit = sub.add_parser("fit")
    for key in ("control", "original", "extra"):
        fit.add_argument("--" + key, type=Path, required=True)
    sweep = sub.add_parser("stress")
    freeze = sub.add_parser("freeze")
    score = sub.add_parser("score")
    for command in (fit, freeze, score, sweep):
        command.add_argument("--output", type=Path, required=True)
    score.add_argument("--references", type=Path, required=True)
    args = parser.parse_args(argv)
    out = args.output
    if args.action == "fit":
        control = decoder.load(args.control)
        if any((out / (name + ".json")).exists() for name in MODELS):
            raise FileExistsError("Choose a new output directory")
        result = _fit(
            control,
            _rows(args.original, PRIOR),
            _rows(args.extra, cohort.COARSE),
            _rows(args.extra, cohort.FINE | cohort.FINEWIDE),
        )
        decoder.save(out / "continuous.json", control)
        decoder.save(out / "geometry.json", result)
    elif args.action == "stress":
        model = _paired(out)["geometry"]
        write(
            out / "ISLAND_GEOMETRY_STRESS.json",
            {"model": model["sha256"], "sweeps": stress(model)},
        )
    elif args.action == "freeze":
        for model in _paired(out).values():
            for panel in PANELS:
                scoring._forecast(out, model, panel=panel, predictor=decoder)
    else:
        _score(out, args.references, _paired(out))


if __name__ == "__main__":
    main()
