"""Fit a frozen-geometry residual and compare signed forecasts on disjoint ICs."""

import argparse
import csv
from pathlib import Path
from statistics import median

from research.pc_transfer_emulator.validated.run import write

from . import island_aperture_training as training
from . import island_distilled_score as score
from . import island_front_risk as risk
from . import island_geometry_data as cohort
from . import island_geometry_pilot as prior
from . import island_latent_trajectory as decoder
from . import island_ordered_pilot as pilot
from . import island_response_model as response
from . import island_survival_inventory as survival

SPLITS = ("fineearly", "finelearn", "finewide", *cohort.RESPONSE)
MODELS = ("geometry", "response")
NEW = ("response_v3", "confirmation_v4")
PANELS = (*prior.PANELS, *NEW)
EXTRA_PANEL = "power_v5"
TRIALS = (*MODELS, "overlap")


def _validate(control, model, *, overlap=False):
    prior._validate(control)
    original = set(control["training_seeds"])
    added = {c[0] for cases in cohort.RESPONSE.values() for c in cases.values()}
    if overlap:
        added.update(c[0] for c in cohort.TRANSITION.values())
    held = {c[0] for p in (*PANELS, EXTRA_PANEL) for c in score._cases(p).values()}
    if (
        model["geometry"].get("base_sha256") != control["sha256"]
        or model["parent"] != control["parent"]
        or set(model["training_seeds"]) != original | added
        or added & original
        or (held & (original | added | set(model["spectral_training_seeds"])))
    ):
        raise ValueError("Unexpected baseline, training sample or evaluation seed")


def _inventory(control, rows, *, overlap=False):
    subsets = ("fineearly", "finelearn", "finewide", "reservoir", "knee")
    if overlap:
        subsets += ("transition",)
    data = [row for k in subsets for row in rows[k]]
    head = survival.fit(
        control["parent"]["inventory"],
        prior._inventory(data),
        training_seeds=set(control["training_seeds"]) | set(prior._seeds(data)),
        field_model=control["geometry"]["fields"][0],
        directions=1536,
        algebraic=overlap,
    )
    if "survival" not in head:
        raise ValueError("Missing late survival calibration")
    return head


def _fit(control, root):
    prior._validate(control)
    cases = {name: cohort.SPLITS[name] for name in SPLITS}
    records = {name: prior._rows(root / name, split) for name, split in cases.items()}
    head = _inventory(control, records)
    examples = list(training.examples(control, (r for k in SPLITS for r in records[k])))
    return response.package(
        control, head, aperture=training.pair(examples), front_risk=risk.configuration()
    )


def _paired(out):
    models = {name: decoder.load(out / (name + ".json")) for name in MODELS}
    _validate(models["geometry"], models["response"])
    return models


def _extend(out, root, models):
    baseline = models["geometry"]
    old = models["response"]["geometry"]
    records = {
        k: prior._rows(root / k, cohort.SPLITS[k])
        for k in (
            "fineearly",
            "finelearn",
            "finewide",
            "reservoir",
            "knee",
            "transition",
        )
    }
    model = response.package(
        baseline,
        _inventory(baseline, records, overlap=True),
        aperture=old["aperture"],
        front_risk=old["front_risk"],
        concentrate=True,
    )
    _validate(baseline, model, overlap=True)
    if (out / "overlap.json").exists():
        raise FileExistsError("Overlap model already fitted")
    decoder.save(out / "overlap.json", model)
    write(
        out / "ISLAND_OVERLAP_TRAINING.json",
        cohort.verify(root / "transition", cohort.TRANSITION),
    )


def _diagnostic(records):
    """Distinguish inadequate neutral mass from errors in spatial allocation."""
    active = [
        row
        for result in records
        for row in result["fields"].values()
        if not row["power"]["reference_within_one_ulp_of_ionized"]
    ]

    def breakdown(fields):
        raw, normalized, bounds = [], [], []
        for field in fields:
            bins = [
                b
                for b in field["power"]["bins"]
                if b["primary"] and b["reference_power"] > 0
            ]
            for key, values in (("signed_raw", raw), ("signed_normalized", normalized)):
                if bins and all(b[key] is not None for b in bins):
                    values.append(max(abs(b[key]) for b in bins))
            m, t = field["mass_xhi"], field["reference_mass_xhi"]
            if bins and t > 0:
                bounds.append(abs(m * m - t * t) / (m * m + t * t))
        tol = score.study.POWER_TOL
        return {
            "active": len(fields),
            "primary_passed": sum(r["power"]["primary_pass"] for r in fields),
            "raw_defined": len(raw),
            "normalized_defined": len(normalized),
            "raw_passed": sum(x <= tol for x in raw),
            "normalized_passed": sum(x <= tol for x in normalized),
            "median_primary_raw_max": median(raw) if raw else None,
            "median_primary_normalized_max": median(normalized) if normalized else None,
            "mass_precludes_joint_power": sum(x > tol for x in bounds),
        }

    late = [
        row
        for row in active
        if row["redshift"] == 6.5
        and row["box_len"] == 16
        and row["reference_unabsorbed_per_H"] > row["reference_mass_xhi"]
    ]
    return {"active": breakdown(active), "late_8cube_above_one_photon": breakdown(late)}


def _score(out, refs, models):
    overlap = "overlap" in models
    panels = (*PANELS, EXTRA_PANEL) if overlap else PANELS
    prefix = "ISLAND_OVERLAP" if overlap else "ISLAND_RESPONSE"
    # Authenticate every forecast before reading any matched teacher prediction.
    paths = {}
    for name, model in models.items():
        for panel in panels:
            path = out / panel / model["sha256"] / "forecast.json"
            info = score._receipt(path)
            if (
                info["panel"] != panel
                or info["model_sha256"] != model["sha256"]
                or info["runtime_sources"] != score._implementation(model, decoder)
            ):
                raise ValueError(
                    "Forecast uses a different model, cohort or implementation"
                )
            paths[name, panel] = path
    results = {}
    for (name, panel), path in paths.items():
        record = score._score(refs / panel, path)
        results[name, panel] = record
        write(out / f"{panel}_{name}.json", record)
    groups = {
        "development": PANELS if overlap else prior.PANELS,
        "independent": (EXTRA_PANEL,) if overlap else NEW,
        "all": panels,
        **{p: (p,) for p in panels},
    }
    summary = {
        label: {
            name: prior._summary([results[name, p] for p in group]) for name in models
        }
        for label, group in groups.items()
    }
    if overlap:
        # All three panels are out of sample for the first two models only.
        # The overlap follow-up was designed after examining the first two.
        summary["frozen_models_54"] = {
            name: prior._summary([results[name, p] for p in (*NEW, EXTRA_PANEL)])
            for name in MODELS
        }
    summary["power_diagnostics"] = {
        label: {name: _diagnostic([results[name, p] for p in group]) for name in models}
        for label, group in groups.items()
        if label in ("development", "independent", "all")
    }
    summary["adjacent_history"] = {
        name: prior._steps(results[name, "history_v2"]["fields"]) for name in models
    }
    summary["models"] = {name: m["sha256"] for name, m in models.items()}
    write(out / f"{prefix}_SUMMARY.json", summary)
    rows = [
        row
        for name, model in models.items()
        for panel in panels
        for row in pilot._panel_rows(out, name, panel, model)
    ]
    with (out / f"{prefix}_PILOT.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def main(argv=None):
    """Reproduce the native pilot using the seven named training directories."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--overlap",
        action="store_true",
        help="Include the follow-up fit and new confirmation panel",
    )
    sub = parser.add_subparsers(dest="action", required=True)
    fit = sub.add_parser("fit")
    fit.add_argument("--geometry", type=Path, required=True)
    fit.add_argument("--data", type=Path, required=True)
    sub.add_parser("extend").add_argument("--data", type=Path, required=True)
    freeze = sub.add_parser("freeze")
    freeze.add_argument("--panel", choices=(*PANELS, EXTRA_PANEL))
    freeze.add_argument("--model", choices=TRIALS)
    sub.add_parser("stress")
    sub.add_parser("score").add_argument("--references", type=Path, required=True)
    args = parser.parse_args(argv)
    out = args.output
    if args.action == "fit":
        if any((out / (name + ".json")).exists() for name in MODELS):
            raise FileExistsError("Choose a fresh study output")
        control = decoder.load(args.geometry)
        result = _fit(control, args.data)
        _validate(control, result)
        decoder.save(out / "geometry.json", control)
        decoder.save(out / "response.json", result)
        write(
            out / "ISLAND_RESPONSE_TRAINING.json",
            {k: cohort.verify(args.data / k, cohort.SPLITS[k]) for k in SPLITS},
        )
        return
    models = _paired(out)
    if args.action == "extend":
        _extend(out, args.data, models)
        return
    panels = PANELS
    if args.overlap:
        models["overlap"] = decoder.load(out / "overlap.json")
        _validate(models["geometry"], models["overlap"], overlap=True)
        panels = (*PANELS, EXTRA_PANEL)
    if args.action == "freeze":
        if args.model and args.model not in models:
            parser.error("Use --overlap before freeze for the additional model")
        for name in [args.model] if args.model else models:
            for panel in [args.panel] if args.panel else panels:
                score._forecast(out, models[name], panel=panel, predictor=decoder)
    elif args.action == "stress":
        model = models["overlap" if args.overlap else "response"]
        write(
            out
            / (
                "ISLAND_OVERLAP_STRESS.json"
                if args.overlap
                else "ISLAND_RESPONSE_STRESS.json"
            ),
            {"model": model["sha256"], "sweeps": prior.stress(model)},
        )
    else:
        _score(out, args.references, models)


if __name__ == "__main__":
    main()
