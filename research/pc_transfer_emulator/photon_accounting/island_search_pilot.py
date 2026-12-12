"""Freeze all candidate forecasts before opening the next IC panel."""

import argparse
import csv
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from research.pc_transfer_emulator.validated.run import write

from . import island_competition_pilot as pilot
from . import island_distilled_emulator as base
from . import island_distilled_score as score
from . import island_geometry_pilot as prior
from . import island_latent_trajectory as decoder

DEV = (*pilot.DEV, *pilot.BLIND)
PANEL = "final_v7"
OLD = "guard_extended_inverse_tail"
CONTROL = "previous"
DATA = (*pilot.EXPANDED, "tail7")


def calibrate(parent, root, *, kind="tail", splits=DATA, **options):
    """Fit a native scalar law on 32-pulse training labels only."""
    if kind == "tail":
        from . import island_tail_inventory as fit
    elif kind == "activation":
        from . import island_exposure_inventory as fit
    else:
        raise ValueError("Unregistered scalar law")
    records = pilot.rows(root, splits)
    inv = fit.fit(
        parent["parent"]["inventory"],
        prior._inventory(records),
        training_seeds=set(parent["training_seeds"]) | set(prior._seeds(records)),
        field_model=parent["geometry"]["fields"][0],
        directions=1536,
        **options,
    )
    if kind not in inv:
        raise ValueError("Missing calibration")
    return inv


def validate(m):
    """Exclude every development and holdout IC, including child-head lineage."""
    decoder._verify(m)
    training = set(m["training_seeds"])
    spectral = set(m.get("spectral_training_seeds", ()))
    dev = {c[0] for p in DEV for c in score._cases(p).values()}
    final = {c[0] for c in score._cases(PANEL).values()}
    if dev & final or (training | spectral) & (dev | final) or training & spectral:
        raise ValueError("Non-independent initial conditions")
    for part in m["geometry"].values():
        if isinstance(part, dict) and set(part.get("training_seeds", ())) - training:
            raise ValueError("Missing training lineage")


def variant(parent, *, inventory=None, network=None, topology=None, exposure=None):
    """Reuse the signed backbone and track each newly fitted correction."""
    validate(parent)
    parts = parent["geometry"].copy()
    seeds = set(parent["training_seeds"])
    for key, part in (
        ("graph", network),
        ("response_inventory", inventory),
        ("topology", topology),
        ("exposure", exposure),
    ):
        if part is None:
            continue
        required = parts["response_sha256"] if key == "graph" else parent["sha256"]
        if key != "response_inventory" and part["parent_sha256"] != required:
            raise ValueError("Incorrect transfer parent")
        parts[key] = part
        seeds.update(part["training_seeds"])
    body = {k: v for k, v in parent.items() if k != "sha256"}
    body.update(
        geometry=parts, training_seeds=sorted(seeds), transfer_parent=parent["sha256"]
    )
    m = {**body, "sha256": base._digest(body)}
    validate(m)
    return m


def freeze(args):
    """Freeze an entire panel without opening its labels."""
    out, name, p = args
    m = decoder.load(out / (name + ".json"))
    validate(m)
    score._forecast(out, m, panel=p, predictor=decoder)
    pilot._verify_forecast(out, m, p)
    return name, p


def evaluate(out, refs, name, panels):
    """Require current, complete prediction receipts and signed references."""
    m = decoder.load(out / (name + ".json"))
    validate(m)
    files = [pilot._verify_forecast(out, m, p) for p in panels]
    results = []
    for p, file in zip(panels, files, strict=True):
        data = score._score(refs / p, file)
        write(out / f"{p}_{name}.json", data)
        results.append(data)
    return {
        "model": m["sha256"],
        "scores": pilot._summary(results),
        "receipts": {
            p: r["forecast_checksum"] for p, r in zip(panels, results, strict=True)
        },
    }


def development(out, refs, names, workers):
    """Run the existing 180 development cases at all five intensities."""
    with ProcessPoolExecutor(max_workers=workers) as pool:
        tasks = {
            name: [pool.submit(freeze, (out, name, p)) for p in DEV] for name in names
        }
        for name, jobs in tasks.items():
            for job in jobs:
                job.result()
            result = evaluate(out, refs, name, DEV)
            write(out / f"{name}_dev.json", result)
            print(name, result["scores"]["joint"], flush=True)  # noqa: T201


def _ballot(data):
    """Require the full v6 guard. Keep the best diagnostic even on rejection."""
    current = data[CONTROL]["scores"]
    eligible = sorted(k for k, v in data.items() if pilot._guard(v["scores"], current))

    def rank(k):
        return (*pilot._rank(data[k]["scores"]), k)

    selected = min(eligible, key=rank) if eligible else CONTROL
    challenger = min((n for n in data if n != CONTROL), key=rank)
    return {
        "development": data,
        "eligible": eligible,
        "selected": selected,
        "final_models": sorted({CONTROL, selected, challenger}),
        "panel": PANEL,
    }


def lock(out, refs, names, workers=1):
    """Commit the selection and held-out model set once, after fresh rescoring."""
    if CONTROL not in names or len(set(names)) != len(names) or len(names) < 2:
        raise ValueError("Expected distinct candidates and previous control")
    if any((out / PANEL).glob("*/forecast.json")):
        raise ValueError("Cannot change selection after a held-out freeze")
    data = {}
    frozen = json.loads(
        Path(__file__).with_name("ISLAND_COMPETITION_SELECTION.json").read_text()
    )
    with ProcessPoolExecutor(max_workers=workers) as pool:
        jobs = {name: pool.submit(evaluate, out, refs, name, DEV) for name in names}
    for name in names:
        row = jobs[name].result()
        if name == CONTROL and row["model"] != frozen["development"][OLD]["model"]:
            raise ValueError("Incorrect v6 control")
        if row["scores"]["fields"] != 180 or row["model"] in {
            v["model"] for v in data.values()
        }:
            raise ValueError("Missing cases or duplicate model")
        data[name] = row
    plan = _ballot(data)
    with (out / "selection.json").open("x") as stream:
        json.dump(
            {**plan, "checksum": base._digest(plan)},
            stream,
            indent=2,
            sort_keys=True,
            allow_nan=False,
        )
        stream.write("\n")
    return plan


def _load_plan(out):
    plan = json.loads((out / "selection.json").read_text())
    check = plan.pop("checksum")
    if check != base._digest(plan) or plan != _ballot(plan["development"]):
        raise ValueError("Modified search selection")
    for name in plan["final_models"]:
        m = decoder.load(out / (name + ".json"))
        validate(m)
        row = plan["development"][name]
        if row["model"] != m["sha256"]:
            raise ValueError("Modified finalist")
        for p in DEV:
            path = pilot._verify_forecast(out, m, p)
            if score._receipt(path)["checksum"] != row["receipts"][p]:
                raise ValueError("Modified development receipt")
    return plan


def _paired(control, trial):
    """Resample entire ICs rather than redshifts, arms or individual cells."""
    groups = {}

    def vector(r):
        return np.array(
            [
                r["mae"],
                r["scientific_pass"] and r["response"]["pass"],
                r["mask"]["fn"] + r["mask"]["fp"],
                r["islands"]["stable_teacher_islands_recovered"],
                r["islands"]["false_islands"],
                r["gates"]["power"],
                r["gates"]["reserve"],
            ],
            float,
        )

    for name, case in score._cases(PANEL).items():
        a, b = control[name], trial[name]
        if any(
            a[k] != b[k] for k in ("fine_checkpoint_sha256", "coarse_checkpoint_sha256")
        ):
            raise ValueError("Unpaired reference")
        groups.setdefault(case[0], []).append(vector(b) - vector(a))
    totals = np.stack([np.r_[np.sum(v, axis=0), len(v)] for v in groups.values()])
    draws = np.random.default_rng(71501).integers(
        len(totals), size=(10000, len(totals))
    )
    sums = totals[draws].sum(axis=1)
    sample = sums[:, :-1] / sums[:, [-1]]
    mid = totals.sum(0)
    return {
        "independent_ics": len(groups),
        "per_field_candidate_minus_previous": {
            k: {
                "mean": float(mid[j] / mid[-1]),
                "percentile95": np.quantile(sample[:, j], [0.025, 0.975]).tolist(),
            }
            for j, k in enumerate(
                (
                    "mae",
                    "joint",
                    "wrong_cells",
                    "stable_recovered",
                    "false_objects",
                    "power",
                    "reserve",
                )
            )
        },
    }


def heldout(out, refs, workers):
    """Require every locked forecast before reading any held-out label."""
    plan = _load_plan(out)
    names = plan["final_models"]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        list(pool.map(freeze, [(out, name, PANEL) for name in names]))
    if plan != _load_plan(out):
        raise ValueError("Selection changed")
    for name in names:
        pilot._verify_forecast(out, decoder.load(out / (name + ".json")), PANEL)
    summary = {name: evaluate(out, refs, name, (PANEL,)) for name in names}
    records = {
        name: json.loads((out / f"{PANEL}_{name}.json").read_text()) for name in names
    }
    contrasts = {
        name: _paired(records[CONTROL]["fields"], r["fields"])
        for name, r in records.items()
        if name != CONTROL
    }
    rows = []
    for name, r in records.items():
        for key, field in r["fields"].items():
            seed, arm, z, e = score._cases(PANEL)[key]
            power = field["power"]
            row = dict(
                model=name,
                case=key,
                seed=seed,
                arm=arm,
                z=z,
                energy=e,
                mae=field["mae"],
                mass=field["mass_xhi"],
                truth_mass=field["reference_mass_xhi"],
                volume=field["mean_xhi"],
                truth_volume=field["reference_xhi"],
                raw_max=power["raw_max"],
                normalized_max=power["normalized_max"],
                measurable=not power["reference_within_one_ulp_of_ionized"],
                primary=power["primary_pass"],
                ledger_relative=field["relative_photon_residual"],
                reserve_error=field["reserve_error_per_H"],
                continuous=field["response"]["pass"],
                joint=field["scientific_pass"] and field["response"]["pass"],
                **field["gates"],
            )
            row.update({k: field["mask"][k] for k in ("tp", "fp", "fn")})
            row.update(
                {
                    k: field["islands"][k]
                    for k in (
                        "stable_teacher_islands",
                        "stable_teacher_islands_recovered",
                        "false_islands",
                    )
                }
            )
            rows.append(row)
    with (out / "heldout.csv").open("w") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    selected = summary[plan["selected"]]["scores"]
    write(
        out / "summary.json",
        {
            "selection_checksum": base._digest(plan),
            "selected": plan["selected"],
            "heldout": summary,
            "paired": contrasts,
            "all_pass": selected["all_pass"],
        },
    )


def main(argv=None):
    """Replay validation from the fitted checkpoints."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("dev", "lock", "heldout", "stress"))
    cli.add_argument("out", type=Path)
    cli.add_argument("refs", type=Path)
    cli.add_argument("names", nargs="*")
    cli.add_argument("--workers", default=1, type=int)
    args = cli.parse_args(argv)
    if args.action == "dev":
        development(args.out, args.refs, args.names, args.workers)
    elif args.action == "lock":
        lock(args.out, args.refs, args.names, args.workers)
    elif args.action == "heldout":
        heldout(args.out, args.refs, args.workers)
    else:
        for name in _load_plan(args.out)["final_models"]:
            write(
                args.out / f"{name}_stress.json",
                prior.stress(decoder.load(args.out / (name + ".json"))),
            )


if __name__ == "__main__":
    main()
