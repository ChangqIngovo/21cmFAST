"""Benchmark the sealed 8L front model, its parent and the incumbent on matched fields."""

import argparse
import hashlib
import json
from functools import partial
from pathlib import Path
from statistics import median
from time import perf_counter, process_time

import numpy as np

from . import island_front_path_model as front
from . import island_multifidelity_data as small
from . import island_path_forecast as parent
from . import island_v3_gadi_data as gadi
from . import island_v3_gadi_score as production
from . import island_v3_pilot as pilot
from . import island_v3_study as study
from .final_teacher_check import _checksum, _digest
from .island_pilot import _draw
from .pretraining_audit import SPLITS


def _pilot_case(work, seed):
    s, c = _draw(seed)
    fine, ledger = small._read(work, seed, 1536, s, c)
    coarse, _ = small._read(work, seed, 384, s, c)
    focus = {}
    if seed == 91064057:
        centre = np.array((5, 10, 11))
        faces = [(centre + d) % len(c) for e in np.eye(3, dtype=int) for d in (-e, e)]
        focus = {"island": [centre.tolist()], "shell": [v.tolist() for v in faces]}
    return (
        s,
        c,
        fine,
        coarse,
        ledger["unabsorbed"],
        focus,
        {},
        {"fine_checkpoint_sha256": ledger["checkpoint_sha256"]},
    )


def _gadi_case(study_root, work, seed, arm, z):
    if seed != 107097:
        fields, sha, ic = gadi.inputs(study_root, work, seed, z, arm)
        required = seed not in gadi.HISTORY_SEEDS or z in gadi.ANCHORS
        path = work / gadi.reference_case(seed, z, arm, 1536) / "result.json"
        if required or path.exists():
            fine, rr = gadi.reference(
                study_root, work, seed, z, arm, 1536, fields, sha, ic
            )
            coarse, _ = gadi.reference(
                study_root, work, seed, z, arm, 384, fields, sha, ic
            )
        else:
            fine, coarse, rr = None, None, None
        return (
            fields["s"],
            fields["c"],
            fine,
            coarse,
            rr,
            {},
            {},
            {"native_archive_sha256": sha, "initial_density_sha256": ic},
        )
    if arm != "rising":
        raise ValueError("The archived historical island is seed 107097, rising")
    from .island_convergence import _track, load_case_fields
    from .island_refine_worker import FOCUS_CASE

    angular = Path(json.loads((study_root / "campaign.json").read_text())["angular"])
    refs, fields, summary = load_case_fields(study_root, angular, FOCUS_CASE)
    region = _track(refs, angular)
    focus = {
        name: [cell["ijk"] for cell in region[name]["cells"]]
        for name in ("island", "shell")
    }
    s, c = fields["s"], fields["c"]
    rr = (summary[1536]["boundary_per_H"] + summary[1536]["pending_per_H"]) * float(
        c.sum(dtype=np.longdouble)
    )
    return s, c, refs[1536], refs[384], rr, focus, {"d96": refs[96]}, {}


def _focus(coords, fields):
    if not coords:
        return {}
    regions = {}
    for region, points in coords.items():
        index = tuple(np.asarray(points, dtype=np.intp).reshape(-1, 3).T)
        regions[region] = {
            "cells": [
                {
                    "ijk": list(map(int, p)),
                    **{k: float(v[tuple(p)]) for k, v in fields.items()},
                }
                for p in points
            ],
            "mae_vs_1536": {
                k: float(abs(v[index] - fields["d1536"][index]).mean())
                if points
                else None
                for k, v in fields.items()
                if k != "d1536"
            },
        }
    return regions


def _compare(
    predict, s, c, fine, coarse, rr, focus, other, repetitions, offset, box, z
):
    names = tuple(predict)
    walls = {n: [] for n in names}
    cpus = {n: [] for n in names}
    field = {}
    audit = {}
    for j in range(repetitions):
        first = (offset + j) % len(names)
        for name in names[first:] + names[:first]:
            start = perf_counter()
            cpu = process_time()
            v, a = predict[name](s, c)
            cpus[name].append(process_time() - cpu)
            walls[name].append(perf_counter() - start)
            if name in field and not np.allclose(field[name], v, rtol=0, atol=1.0e-12):
                raise ArithmeticError("Repeated prediction changed during timing")
            field[name], audit[name] = v, a
    rows = {}
    for n in names:
        if fine is not None:
            d = study.assess(field[n], fine, coarse, s, c, z, box, audit[n], rr)
        else:
            d = {
                "scientific_pass": None,
                "mean_xhi": float(field[n].mean()),
                "mass_xhi": float(np.average(field[n], weights=c)),
                "relative_photon_residual": audit[n]["relative_photon_residual"],
                "unabsorbed_per_H": float(
                    audit[n]["predicted_unabsorbed"] / np.sum(c, dtype=np.longdouble)
                ),
            }
        d.update(
            wall_seconds=walls[n],
            cpu_seconds=cpus[n],
            median_wall_seconds=median(walls[n]),
            median_cpu_seconds=median(cpus[n]),
            field_sha256=_digest(field[n]),
        )
        if n != "incumbent":
            factors = (0.999, 0.99999, 1.0, 1.00001, 1.001)
            varied = [
                field[n] if factor == 1.0 else predict[n](s * factor, c)[0]
                for factor in factors
            ]
            d["response"] = {
                **study.response_metrics(varied),
                "source_multipliers": factors,
            }
        rows[n] = d
    return {
        "methods": rows,
        "regions": _focus(focus, {"d1536": fine, "d384": coarse, **other, **field}),
        "front_to_incumbent_wall": median(walls["front"]) / median(walls["incumbent"])
        if "incumbent" in walls
        else None,
        "reference_available": fine is not None,
        "front_vs_parent_mae": float(np.mean(abs(field["front"] - field["c2"]))),
        "front_vs_parent_changed_core_voxels": int(
            np.count_nonzero((field["front"] > 0.9) != (field["c2"] > 0.9))
        ),
        "source_sha256": _digest(s),
        "capacity_sha256": _digest(c),
        "fine_sha256": _digest(fine) if fine is not None else None,
        "coarse_sha256": _digest(coarse) if coarse is not None else None,
    }


def _methods(baseline, overlay, incumbent, box, threads, z):
    kwargs = {
        "redshift": z,
        "box_len": box,
        "threads": threads,
        "periods": 8,
        "phase_mode": "parent_phase",
    }
    methods = {
        "c2": lambda s, c: parent.forecast(baseline, s, c, **kwargs),
        "front": lambda s, c: parent.forecast(overlay, s, c, **kwargs),
    }
    return {"incumbent": incumbent, **methods} if incumbent is not None else methods


def run(
    parent_path,
    front_path,
    work,
    output,
    *,
    cohort,
    threads,
    repetitions,
    gadi_study=None,
    seed=None,
    arm=None,
    redshift=6.5,
    expected_model_sha256=None,
    expected_front_sha256=None,
):
    """Time complete forecasts and attest the paired references for a registered cohort."""
    if not 1 <= threads <= 32 or repetitions < 1:
        raise ValueError("Expected positive timing repetitions and 1 to 32 threads")
    base = parent.load_bundle(
        parent_path,
        candidate="monotone_surrogate",
        expected_model_sha256=expected_model_sha256,
    )
    overlay = front.attach(
        base, front_path, expected_front_sha256=expected_front_sha256
    )
    if gadi_study is None:
        if base["parent_schema"] != "island-fluence-v3":
            raise ValueError("Gadi scoring requires --gadi-study")
        cohorts = {
            "validation": small.VALIDATION,
            "historical": small.REGRESSION,
            "primary": small.BLIND,
            "confirmation": small.CONFIRM,
        }
        if cohort not in cohorts or redshift != 6.5:
            raise ValueError("Pilot cases require z=6.5 and a registered cohort")
        ids = cohorts[cohort]
        if seed is not None and seed not in ids:
            raise ValueError("Realization is outside the requested cohort")
        if arm is not None:
            raise ValueError("Pilot sources have no Gadi slope identifier")
        jobs = [(i, None) for i in ids if seed is None or seed == i]
        box = 32.0
        warm = _draw(small.TRAIN[0])
        inc = partial(pilot._previous, threads=threads)
        inc_digest = _checksum(pilot._baseline())
    else:
        if (
            base["parent_schema"] != "island-fluence-v3-gadi"
            or base["training_commit"] != work.name
        ):
            raise ValueError("Gadi scoring requires local 128-grid weights")
        setname = {
            "validation": "validation",
            "primary": "blind",
            "historical": "historical",
        }.get(cohort)
        ids = (
            (107097,)
            if setname == "historical"
            else gadi.HISTORY_SEEDS
            if cohort == "history"
            else SPLITS.get(setname, ())
        )
        if redshift not in gadi.EPOCHS or (cohort != "history" and redshift != 6.5):
            raise ValueError("Unregistered production redshift")
        if (
            seed not in ids
            or arm not in gadi.ARMS
            or (seed == 107097 and arm != "rising")
        ):
            raise ValueError("Select a registered Gadi cohort, --seed and --arm")
        jobs = [(seed, arm)]
        box = 256.0
        record = gadi.read_result(parent_path)
        inc_model = record["incumbent"]
        inc_digest = _checksum(inc_model)
        inc = (
            partial(production._previous, inc_model, threads=threads)
            if redshift == 6.5
            else None
        )
        fields, _, _ = gadi.inputs(
            gadi_study, work, SPLITS["train"][0], 6.5, gadi.ARMS[0]
        )
        warm = fields["s"], fields["c"]
    predict = _methods(base, overlay, inc, box, threads, redshift)
    for fn in predict.values():
        fn(*warm)
    del warm
    result = []
    for i, (sid, side) in enumerate(jobs):
        row = (
            _pilot_case(work, sid)
            if gadi_study is None
            else _gadi_case(gadi_study, work, sid, side, redshift)
        )
        s, c, fine, coarse, r, coords, other, ident = row
        metrics = _compare(
            predict, s, c, fine, coarse, r, coords, other, repetitions, i, box, redshift
        )
        result.append({"seed": sid, "arm": side, **ident, **metrics})
    summary = {}
    for name in predict:
        items = [r["methods"][name] for r in result]
        if not all(r["reference_available"] for r in result):
            summary[name] = {
                "fields": len(items),
                "all_scientific_passed": None,
                "median_wall_seconds": median(d["median_wall_seconds"] for d in items),
            }
            continue
        summary[name] = {
            "fields": len(items),
            "all_scientific_passed": all(d["scientific_pass"] for d in items),
            "stable_recovered": sum(
                d["islands"]["stable_teacher_islands_recovered"] for d in items
            ),
            "stable_total": sum(d["islands"]["stable_teacher_islands"] for d in items),
            "false_islands": sum(d["islands"]["false_islands"] for d in items),
            "min_precision": min(
                (
                    d["mask"]["precision"]
                    for d in items
                    if d["mask"]["precision"] is not None
                ),
                default=None,
            ),
            "min_recall": min(
                (d["mask"]["recall"] for d in items if d["mask"]["recall"] is not None),
                default=None,
            ),
            "mean_mae": float(np.mean([d["mae"] for d in items])),
            "worst_raw_power": max(
                (
                    d["power"]["raw_max"]
                    for d in items
                    if d["power"]["raw_max"] is not None
                ),
                default=None,
            ),
            "worst_normalized_power": max(
                (
                    d["power"]["normalized_max"]
                    for d in items
                    if d["power"]["normalized_max"] is not None
                ),
                default=None,
            ),
            "median_wall_seconds": median(d["median_wall_seconds"] for d in items),
        }
    for name in predict:
        if name != "incumbent":
            summary[name]["all_response_passed"] = all(
                r["methods"][name]["response"]["pass"] for r in result
            )
    suffix = "" if seed is None else f"_seed{seed}"
    suffix += f"_{arm}" if arm is not None else ""
    if gadi_study is not None:
        suffix += f"_z{redshift:g}"
    output.mkdir(parents=True, exist_ok=True)
    path = output / f"{cohort}{suffix}.json"
    receipt = {
        "schema": "paired-front-score-v1",
        "cohort": cohort,
        "periods": 8,
        "directions": 1536,
        "phase_mode": "parent_phase",
        "redshift": redshift,
        "box_len": box,
        "cpu_threads": threads,
        "repetitions": repetitions,
        "timing": "End-to-end native inference after angular compilation on a distinct training field; method order is rotated across cases and repetitions. Reading checkpoints, scoring and writing receipts are excluded.",
        "parent_bundle_sha256": base["bundle_sha256"],
        "c2_model_sha256": base["model_sha256"],
        "front_model_sha256": overlay["model_sha256"],
        "front_calibration_sha256": overlay["front_calibration_sha256"],
        "front_calibration_origin": overlay["front_calibration_origin"],
        "incumbent_model_sha256": inc_digest,
        "forecast_source_sha256": overlay["extended_source_sha256"],
        "scorer_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "summary": summary,
        "rows": result,
    }
    pilot._signed(path, receipt)
    return path


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("parent", "front", "work", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument(
        "--cohort",
        choices=("validation", "historical", "primary", "confirmation", "history"),
        required=True,
    )
    parser.add_argument("--redshift", type=float, default=6.5)
    parser.add_argument("--gadi-study", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--arm", choices=gadi.ARMS)
    parser.add_argument(
        "--expected-model-sha256", help="Optional independent parent model digest"
    )
    parser.add_argument(
        "--expected-front-sha256",
        help="Optional independent pin for a locally regenerated front calibration",
    )
    parser.add_argument("--threads", type=int, default=2)
    parser.add_argument("--repetitions", type=int, default=3)
    a = vars(parser.parse_args())
    a["parent_path"] = a.pop("parent")
    a["front_path"] = a.pop("front")
    print(run(**a))  # noqa: T201
