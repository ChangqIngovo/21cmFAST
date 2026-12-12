"""Compare scalar reserve laws with identical labels and whole-seed holdouts.

Run with --control geometry.json --data <split-root> --out <new-directory>.
Add --expanded for ensemble6, and --development ISLAND_OVERLAP_PILOT.csv
to replay the 126 previously scored coevals. No spatial forecasts are fitted.

Only seeds independent of the fixed geometry checkpoint can be held out.
The paired reservoir and knee trajectories of the same IC always move together.
The reported power bound is necessary for simultaneous raw and normalized
power accuracy. Passing this bound does not establish spectral agreement.
"""

import argparse
import csv
from pathlib import Path
from statistics import mean, median

import numpy as np

from research.pc_transfer_emulator.validated.run import write

from . import island_competition_inventory as competition
from . import island_distilled_score as score
from . import island_geometry_data as cohort
from . import island_geometry_pilot as pilot
from . import island_inverse_inventory as inverse
from . import island_latent_trajectory as decoder
from . import island_learned_inventory as base
from . import island_survival_inventory as survival
from .island_v3_study import POWER_TOL, RESERVE_ATOL_PER_H, RESERVE_RTOL

_FIXED = ("fineearly", "finelearn", "finewide")
_PAIRED = ("reservoir", "knee", "transition")
_DEVELOPMENT = (*pilot.PANELS, "response_v3", "confirmation_v4", "power_v5")


def _fit(control, training):
    allowed = set(control["training_seeds"]) | set(pilot._seeds(training))
    parent = control["parent"]["inventory"]
    params = {
        "training_seeds": allowed,
        "field_model": control["geometry"]["fields"][0],
        "directions": 1536,
    }
    models = {
        "survival": survival.fit(parent, pilot._inventory(training), **params),
        "product": survival.fit(
            parent, pilot._inventory(training), algebraic=True, **params
        ),
        "competition": competition.fit(parent, pilot._inventory(training), **params),
        "inverse": inverse.fit(parent, pilot._inventory(training), **params),
    }
    for name, model in models.items():
        head = "survival" if name == "product" else name
        if (
            head not in model
            or model["training_seeds"] != models["survival"]["training_seeds"]
        ):
            raise ValueError("Scalar fits do not have the same calibrated cohort")
    return models


def _native(row):
    c, x = row["c"], row["xhi_stages"][-1]
    return {
        **row,
        "reference_mass": float(np.average(x, weights=c)),
        "reference_reserve": float(row["unabsorbed_per_H"][-1]),
        "reference_floor": base._complete_label({**row, "xhi": x}),
    }


def _development(path):
    expected = {
        (panel, name): case
        for panel in _DEVELOPMENT
        for name, case in score._cases(panel).items()
    }
    with path.open(newline="") as stream:
        for row in csv.DictReader(stream):
            if row["model"] != "overlap":
                continue
            case = expected.pop((row["panel"], row["case"]), None)
            if case is None or case != (
                int(row["seed"]),
                row["arm"],
                float(row["z"]),
                float(row["photons_per_H"]),
            ):
                raise ValueError("Unexpected or duplicate development coeval")
            s, c = score._native(case)
            t = float(row["reference_mass"])
            if (
                not 0 <= t <= 1
                or row["reference_floor"] not in ("True", "False")
                or (t == 0 and row["reference_floor"] == "False")
            ):
                raise ValueError("Invalid development reference")
            yield {
                "seed": case[0],
                "arm": case[1],
                "redshift": case[2],
                "box_len": 2 * len(c),
                "periods": 8,
                "s": s,
                "c": c,
                "reference_mass": t,
                "reference_reserve": max(0, t + s.sum() / c.sum() - 1),
                "reference_floor": row["reference_floor"] == "True",
            }
    if expected:
        raise ValueError("Incomplete development panel")


def _measure(models, row):
    s, c = row["s"], row["c"]
    geo = {k: row[k] for k in ("redshift", "box_len", "periods")}
    truth, q = row["reference_mass"], row["reference_reserve"]
    for name, model in models.items():
        if row["seed"] in model["training_seeds"]:
            raise ValueError("Evaluation seed in scalar training")
        x, y, energy = base.curve(model, s, c, **geo)
        if np.min(np.diff(y)) < -1e-14 or np.min(np.diff(x - y)) < -1e-14:
            raise ValueError("Non-monotone scalar ledger")
        mass, reserve = base._mass_at(model, s, c, x, y, energy, **geo)
        bound = None
        if not row["reference_floor"]:
            bound = abs(mass**2 - truth**2) / (mass**2 + truth**2)
        yield {
            "model": name,
            "seed": int(row["seed"]),
            "arm": row["arm"],
            "redshift": geo["redshift"],
            "dimension": len(c),
            "energy": float(energy),
            "reference_mass": truth,
            "reference_reserve": float(q),
            "reference_floor": row["reference_floor"],
            "mass": mass,
            "reserve": reserve,
            "mass_error": abs(mass - truth),
            "ledger_error": abs(mass - 1 + energy - reserve),
            "reserve_pass": bool(
                abs(reserve - q) <= max(RESERVE_ATOL_PER_H, RESERVE_RTOL * q)
            ),
            "joint_bound": bound,
            "power_feasible": None if bound is None else bool(bound <= POWER_TOL),
        }


def _folds(control, records, held_seeds):
    for seed in sorted(held_seeds):
        train = [r for r in records if r["seed"] != seed]
        models = _fit(control, train)
        for row in records:
            if row["seed"] == seed:
                yield from _measure(models, _native(row))


def _summary(rows):
    errors = [r["mass_error"] for r in rows]
    active = [r for r in rows if not r["reference_floor"]]
    return {
        "n": len(rows),
        "seeds": len({r["seed"] for r in rows}),
        "mae": mean(errors),
        "median": median(errors),
        "max_mass_error": max(errors),
        "max_ledger_error": max(r["ledger_error"] for r in rows),
        "reserve_passed": sum(r["reserve_pass"] for r in rows),
        "active": len(active),
        "power_feasible": sum(r["power_feasible"] for r in active),
    }


def _report(out, name, records):
    rows = list(records)
    with (out / f"{name}.csv").open("x", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    summary = {}
    for model in sorted({r["model"] for r in rows}):
        sample = [r for r in rows if r["model"] == model]
        small = [r for r in sample if r["dimension"] == 8 and r["redshift"] == 6.5]
        early = [r for r in small if r["energy"] < 1]
        late = [r for r in small if r["energy"] > 1 and not r["reference_floor"]]
        summary[model] = {
            "all": _summary(sample),
            "below_one": _summary(early),
            "above_one_active": _summary(late),
        }
    write(out / f"{name}.json", summary)


def main(argv=None):
    """Replay training-only folds, followed by optional development comparisons."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--control", type=Path, required=True)
    cli.add_argument("--data", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--expanded", action="store_true")
    cli.add_argument("--development", type=Path)
    args = cli.parse_args(argv)
    control = decoder.load(args.control)
    pilot._validate(control)
    splits = (*_FIXED, *_PAIRED) + (("ensemble6",) if args.expanded else ())
    data = {key: pilot._rows(args.data / key, cohort.SPLITS[key]) for key in splits}
    records = [row for values in data.values() for row in values]
    seeds = {row["seed"] for k in splits if k not in _FIXED for row in data[k]}
    if seeds & (
        set(control["training_seeds"]) | set(control["spectral_training_seeds"])
    ):
        raise ValueError("Cannot hold out seeds already used by frozen models")
    args.out.mkdir(parents=True, exist_ok=False)
    write(
        args.out / "cohort.json",
        {
            "control": control["sha256"],
            "held_seeds": sorted(seeds),
            "splits": {k: len(v) for k, v in data.items()},
        },
    )
    if args.expanded:
        old = [r for k in (*_FIXED, *_PAIRED) for r in data[k]]
        frozen = _fit(control, old)
        _report(
            args.out,
            "independent96",
            (s for row in data["ensemble6"] for s in _measure(frozen, _native(row))),
        )
    _report(args.out, "folds", _folds(control, records, seeds))
    if args.development:
        models = _fit(control, records)
        _report(
            args.out,
            "development",
            (
                s
                for row in _development(args.development)
                for s in _measure(models, row)
            ),
        )


if __name__ == "__main__":
    main()
