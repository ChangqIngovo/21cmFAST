"""Compare 8L readouts on frozen descriptors, holding out both slopes of each seed."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter
from types import ModuleType

import numpy as np

from research.pc_transfer_emulator.gadi_campaign.submit import _save

from . import island_cached_model as model
from . import island_static_experiment as experiment
from . import island_static_model as network
from . import island_static_transfer as transfer
from . import island_v3_study as study


def _load(path: Path, case: tuple, threads: int) -> network.Field:
    s, c, coarse, fine = case
    if (
        c.ndim != 3
        or len(set(c.shape)) != 1
        or any(a.shape != c.shape or not np.isfinite(a).all() for a in case)
        or np.any(c <= 0)
        or np.any(s < 0)
        or any(np.any((a < 0) | (a > 1)) for a in (coarse, fine))
    ):
        raise ValueError(f"Invalid 8L case for {path}")
    field = transfer._cache(path, s, c, threads, read_only=True)
    h, idx = field.history, field.ids
    if h.ndim != 1 or not 0 < h.size <= 72 or np.any(h < 0) or h[-1] >= 2e-7:
        raise ValueError(f"Unconverged 8L cache at {path}")
    if (
        idx.ndim != 1
        or idx.dtype.kind not in "iu"
        or (
            idx.size
            and (idx[0] < 0 or idx[-1] >= c.size or np.any(idx[1:] <= idx[:-1]))
        )
        or field.upper.shape != c.shape
        or field.density.shape != c.shape
        or np.any(field.density <= 0)
        or np.any(field.base < 0)
        or np.any(field.base > field.upper)
        or np.any(field.upper > 1)
        or field.reserve < 0
        or field.energy < 0
    ):
        raise ValueError(f"Invalid 8L descriptor geometry or bounds at {path}")
    return field


def _assess(x: np.ndarray, audit: dict, case: tuple) -> dict:
    s, c, coarse, fine = case
    atoms = float(c.sum(dtype=np.longdouble))
    photons = float(s.sum(dtype=np.longdouble))
    reference = max(0.0, photons - float(np.sum((1 - fine) * c, dtype=np.longdouble)))
    row = study.assess(
        x,
        fine,
        coarse,
        s,
        c,
        6.5,
        2.0 * len(c),
        {"predicted_unabsorbed": atoms * audit["reserve"]},
        reference,
    )
    row["onset"] = audit
    row["gates"]["onset"] = audit["onset_stopped"]
    row["scientific_pass"] = all(row["gates"].values())
    return row


def _aggregate(pairs: list[dict]) -> dict:
    rows = [pair["fields"][arm] for pair in pairs for arm in experiment.ARMS]
    responses = [pair["response"] for pair in pairs]
    grid = [r["grid"] for r in rows]
    gates = {k: sum(r["gates"][k] for r in rows) for k in rows[0]["gates"]}
    passing_pairs = sum(
        r["mean_xhi"]["amplitude_pass"] and r["mass_xhi"]["amplitude_pass"]
        for r in responses
    )

    def worst(key: str, data: list[dict], *, minimum: bool = False) -> float | None:
        values = (r[key] for r in data if r[key] is not None)
        return (min if minimum else max)(values, default=None)

    return {
        "fields": len(rows),
        "missed_singletons": sum(r["by_size"][0]["missed_islands"] for r in rows)
        if all(r.get("by_size") for r in rows)
        else None,
        "false_singletons": sum(r["by_size"][0]["false_islands"] for r in rows)
        if all(r.get("by_size") for r in rows)
        else None,
        "mean_mae": float(np.mean([r["mae"] for r in rows])),
        "primary_raw_max": worst("primary_raw_max", rows),
        "primary_normalized_max": worst("primary_normalized_max", rows),
        "all_shell_raw_max": worst("all_shell_raw_max", rows)
        if all("all_shell_raw_max" in r for r in rows)
        else None,
        "all_shell_normalized_max": worst("all_shell_normalized_max", rows)
        if all("all_shell_normalized_max" in r for r in rows)
        else None,
        "primary_passes": sum(r["primary_pass"] for r in rows),
        "min_precision": worst("precision", grid, minimum=True),
        "min_recall": worst("recall", grid, minimum=True),
        "min_iou": worst("iou", grid, minimum=True),
        "min_stable_island_recall": worst("stable_island_recall", rows, minimum=True),
        "missed_islands": sum(r["missed_islands"] for r in rows),
        "false_islands": sum(r["false_islands"] for r in rows),
        "reserve_mae_per_H": float(
            np.mean([abs(r["reserve_error_per_H"]) for r in rows])
        ),
        "reserve_passes": gates["reserve"],
        "max_relative_photon_residual": max(
            r["relative_photon_residual"] for r in rows
        ),
        "max_abs_volume_slope_error_pp": max(
            abs(r["mean_xhi"]["error_pp"]) for r in responses
        ),
        "max_abs_mass_slope_error_pp": max(
            abs(r["mass_xhi"]["error_pp"]) for r in responses
        ),
        "passing_slope_pairs": passing_pairs,
        "gate_passes": gates,
        "passing_fields": sum(r["coeval_pass"] for r in rows),
        "all_checks_passed": passing_pairs == len(pairs)
        and all(r["coeval_pass"] for r in rows),
    }


def summarize(folds: dict) -> dict:
    """Compare modes over the same paired holdouts.

    Parameters
    ----------
    folds : dict
        Seed to mode to paired fields and response, as in the 8L transfer report.

    Returns
    -------
    dict
        Per-mode counts and errors. Extrema use defined values only.
    """
    if (
        not folds
        or not (modes := next(iter(folds.values())).keys())
        or any(f.keys() != modes for f in folds.values())
    ):
        raise ValueError("Expected nonempty 8L folds with identical modes")
    return {mode: _aggregate([f[mode] for f in folds.values()]) for mode in modes}


def run(work: Path, cases: dict, *, cache: Path, threads: int) -> None:
    """Validate cached 8L readouts and save each held-out prediction.

    Parameters
    ----------
    work : Path
        New campaign directory.
    cases : dict
        Paired source, capacity and two angular references keyed by seed and arm.
    cache : Path
        Read-only directory of converged source-only descriptors.
    threads : int
        CPU budget for concurrent loads and held-out fits.
    """
    keys = [(seed, arm) for seed in transfer.SEEDS for arm in experiment.ARMS]
    if (
        set(cases) != set(keys)
        or not 1 <= threads <= 32
        or work.resolve() == cache.resolve()
    ):
        raise ValueError(
            "Need three paired 8L cases, a valid CPU budget and separate output"
        )
    start = perf_counter()

    def load(key: tuple) -> network.Field:
        field = _load(cache / f"features_{key[0]}_{key[1]}.npz", cases[key], 1)
        return model.augment(field, *cases[key][:2])

    with ThreadPoolExecutor(max_workers=min(3, threads)) as pool:
        states = dict(zip(keys, pool.map(load, keys), strict=True))
    loaded = perf_counter()
    folds = cross_validate(work, cases, states, model, threads=threads)
    save_summary(
        work,
        {
            "schema": model.SCHEMA,
            "cache_schema": transfer.SCHEMA,
            "cache": str(cache),
            "complete": True,
            "periods": 8,
            "encoder_directions": 96,
            "reference_directions": 384,
            "teacher_doses": 32,
            "redshift": 6.5,
            "load_and_augment_seconds": loaded - start,
            "fit_and_evaluation_seconds": perf_counter() - loaded,
            "all_training_encodings_converged": True,
            "aggregate": summarize(folds),
            "folds": folds,
            "full_release_passed": False,
        },
    )


def _summary(row: dict) -> dict:
    return {
        **transfer._summary(row),
        "by_size": row["islands"]["by_size"],
        "all_shell_raw_max": row["power"]["raw_max"],
        "all_shell_normalized_max": row["power"]["normalized_max"],
        "reference_reserve_per_H": row["reference_unabsorbed_per_H"],
        "absolute_errors_above_0p1": row["grids_abs_delta_gt_0p1"],
    }


def cross_validate(
    work: Path,
    cases: dict,
    states: dict,
    readout: ModuleType,
    *,
    threads: int,
    previous: dict[int, dict] | None = None,
) -> dict:
    """Fit and evaluate both arms of three distinct holdouts using source-only states.

    For refinement, previous maps each held-out seed to its verified parent
    model. Pass only the corresponding parent to each fold's training call.
    """
    keys = [(seed, arm) for seed in transfer.SEEDS for arm in experiment.ARMS]
    if set(states) != set(keys) or set(cases) != set(keys) or not 1 <= threads <= 32:
        raise ValueError("Need exactly three paired initial conditions")

    def fold(seed: int) -> dict:
        train = [k for k in keys if k[0] != seed]
        samples = [(states[k], cases[k][3]) for k in train]
        head = (
            readout.fit(samples)
            if previous is None
            else readout.fit(previous[seed], samples)
        )
        head["training_seeds"] = sorted({k[0] for k in train})
        _save(work / f"model_except_{seed}.json", head)
        pairs = {mode: {} for mode in readout.MODES}
        for arm in experiment.ARMS:
            key = seed, arm
            predictions = readout.predict_all(head, states[key])
            if predictions.keys() != pairs.keys():
                raise ValueError("Missing or unexpected 8L prediction mode")
            for mode, (x, audit) in predictions.items():
                row = _assess(x, audit, cases[key])
                pairs[mode][arm] = row
                label = f"{seed}_{arm}_{mode}"
                experiment._write(work / f"{label}.npz", xHI=x)
                _save(work / f"{label}.json", row)
        return {
            mode: {
                "fields": {arm: _summary(row) for arm, row in pair.items()},
                "response": transfer._responses(pair),
            }
            for mode, pair in pairs.items()
        }

    with ThreadPoolExecutor(max_workers=min(3, threads)) as pool:
        return dict(
            zip(map(str, transfer.SEEDS), pool.map(fold, transfer.SEEDS), strict=True)
        )


def save_summary(work: Path, report: dict) -> None:
    """Publish a short text table before the full JSON completion marker."""

    def pct(x: float | None) -> str:
        return "-" if x is None else f"{100 * x:.2f}"

    with NamedTemporaryFile("w", dir=work, delete=False) as out:
        out.write(
            "model  fields  MAE  min_P%  min_R%  worst_PS%  worst_norm%  missed  false  missed_1  false_1  power_ok  reserve_ok  islands_ok  fields_ok  slope_pairs_ok  max_mass_err_pp  max_vol_err_pp  all_ok\n"
        )
        for name, a in report["aggregate"].items():
            values = (
                name,
                a["fields"],
                f"{a['mean_mae']:.6g}",
                pct(a["min_precision"]),
                pct(a["min_recall"]),
                pct(a["all_shell_raw_max"]),
                pct(a["all_shell_normalized_max"]),
                a["missed_islands"],
                a["false_islands"],
                a["missed_singletons"],
                a["false_singletons"],
                a["gate_passes"]["power"],
                a["reserve_passes"],
                a["gate_passes"]["objects"],
                a["passing_fields"],
                a["passing_slope_pairs"],
                f"{a['max_abs_mass_slope_error_pp']:.5g}",
                f"{a['max_abs_volume_slope_error_pp']:.5g}",
                a["all_checks_passed"],
            )
            out.write("  ".join(map(str, values)) + "\n")
    Path(out.name).replace(work / "overview.txt")
    _save(work / "summary.json", report)
