"""Refine ordered 384-direction readouts with paired holdouts and frozen replay."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

from . import island_cached_study as study
from . import island_ordered as ordered
from . import island_ordered_model as baseline
from . import island_ordered_study as source
from . import island_refine_model as model
from . import island_static_experiment as experiment
from . import island_static_transfer as transfer


def _parents(cache: Path) -> tuple[dict, dict]:
    """Check the archived settings and exact training ICs before using any labels."""
    summary = json.loads((cache / "summary.json").read_text())
    expected = {
        "schema": baseline.SCHEMA,
        "encoder": ordered.EXTENDED_SCHEMA,
        "periods": 8,
        "redshift": 6.5,
        "encoder_directions": 384,
        "reference_directions": 384,
        "teacher_doses": 32,
        "min_fraction": baseline.FRACTION,
    }
    if (
        summary.get("complete") is not True
        or any(summary.get(key) != value for key, value in expected.items())
        or set(summary.get("folds", {})) != set(map(str, transfer.SEEDS))
    ):
        raise ValueError(f"Incompatible ordered campaign at {cache}")
    parents = {}
    for seed in transfer.SEEDS:
        head = json.loads((cache / f"model_except_{seed}.json").read_text())
        baseline._check(head)
        if head.get("training_seeds") != sorted(set(transfer.SEEDS) - {seed}):
            raise ValueError(f"Unexpected training seeds for holdout {seed}")
        parents[seed] = head
    return parents, summary["folds"]


def _replay(folds: dict, archived: dict) -> dict:
    """Check per-arm reproduction before publishing a new completion marker."""
    errors = []
    for seed, scores in folds.items():
        for arm in experiment.ARMS:
            current = scores["guarded43"]["fields"][arm]
            old = archived[seed]["guarded43"]["fields"][arm]
            delta = (
                abs(current["mae"] - old["mae"]),
                abs(current["onset"]["reserve"] - old["onset"]["reserve"]),
            )
            # The single-precision spatial MLP can vary slightly across BLAS
            # implementations. Reserve and mass projection use double precision.
            if not (delta[0] <= 5e-8 and delta[1] <= 1e-12):
                raise ValueError(
                    f"Archived guarded43 replay differs at {seed} {arm}: {delta}"
                )
            errors.append(delta)
    return {
        "fields": len(errors),
        "max_abs_mae_change": max(q[0] for q in errors),
        "max_abs_reserve_change_per_H": max(q[1] for q in errors),
    }


def _by_slope(work: Path, folds: dict) -> dict:
    """Expose rising and falling results separately to retain small-island failures."""
    groups = {}
    with NamedTemporaryFile("w", dir=work, delete=False) as output:
        output.write(
            "model  slope  fields  grid_errors  missed  false  matched_1to7  stable_1to7  matched_8plus  stable_8plus  fields_ok\n"
        )
        for name in next(iter(folds.values())):
            groups[name] = {}
            for arm in experiment.ARMS:
                fields = [v[name]["fields"][arm] for v in folds.values()]
                row = {
                    "fields": len(fields),
                    "grid_disagreements": sum(
                        f["grid"]["fp"] + f["grid"]["fn"] for f in fields
                    ),
                    "missed": sum(f["missed_islands"] for f in fields),
                    "false": sum(f["false_islands"] for f in fields),
                }
                ratios = []
                for label, small in (("1to7", True), ("8plus", False)):
                    bins = [
                        q
                        for f in fields
                        for q in f["by_size"]
                        if (q["min_cells"] < 8) == small
                    ]
                    for kind, found, total in (
                        ("matched", "matched_teacher_iou_gt_half", "teacher_islands"),
                        (
                            "stable",
                            "stable_teacher_islands_recovered",
                            "stable_teacher_islands",
                        ),
                    ):
                        num, den = (
                            sum(q[found] for q in bins),
                            sum(q[total] for q in bins),
                        )
                        row[kind + "_" + label] = {"recovered": num, "reference": den}
                        ratios.append(f"{num}/{den}" if den else "-")
                row["fields_ok"] = sum(f["coeval_pass"] for f in fields)
                groups[name][arm] = row
                output.write(
                    "  ".join(
                        map(
                            str,
                            (
                                name,
                                arm,
                                len(fields),
                                row["grid_disagreements"],
                                row["missed"],
                                row["false"],
                                *ratios,
                                row["fields_ok"],
                            ),
                        )
                    )
                    + "\n"
                )
    Path(output.name).replace(work / "by_slope.txt")
    return groups


def run(work: Path, cases: dict, *, cache: Path, threads: int) -> None:
    """Refine each fold using only the two ICs of its frozen parent.

    Parameters
    ----------
    work : Path
        Separate directory for new models, held-out fields and diagnostics.
    cases : dict
        Source, capacity and two registered references per seed and slope.
    cache : Path
        Read-only ordered campaign containing all three models and six 384
        descriptors. Missing states fail immediately without retracing.
    threads : int
        CPU allocation for up to three concurrent holdouts.
    """
    keys = [(seed, arm) for seed in transfer.SEEDS for arm in experiment.ARMS]
    if set(cases) != set(keys) or not 1 <= threads <= 32:
        raise ValueError("Expected three paired seeds and a valid CPU budget")
    if work.resolve().is_relative_to(cache.resolve()):
        raise ValueError("Use a separate output directory outside the ordered cache")
    start = perf_counter()
    parents, archived = _parents(cache)

    def load(key: tuple) -> dict:
        path = cache / f"ordered_{key[0]}_{key[1]}_384.npz"
        field, rate, _ = source._state(path, *cases[key][:2], 384, read_only=True)
        return {384: field, "rate": rate}

    with ThreadPoolExecutor(max_workers=min(3, threads)) as pool:
        states = dict(zip(keys, pool.map(load, keys), strict=True))
    loaded = perf_counter()
    folds = study.cross_validate(
        work, cases, states, model, threads=threads, previous=parents
    )
    replay = _replay(folds, archived)
    study.save_summary(
        work,
        {
            "schema": model.SCHEMA,
            "cache": str(cache),
            "cache_schema": baseline.SCHEMA,
            "encoder": ordered.EXTENDED_SCHEMA,
            "complete": True,
            "periods": 8,
            "redshift": 6.5,
            "encoder_directions": 384,
            "reference_directions": 384,
            "teacher_doses": 32,
            "min_fraction": baseline.FRACTION,
            "baseline_replay": replay,
            "by_slope": _by_slope(work, folds),
            "load_seconds": loaded - start,
            "fit_and_evaluation_seconds": perf_counter() - loaded,
            "aggregate": study.summarize(folds),
            "folds": folds,
            "full_release_passed": False,
        },
    )
