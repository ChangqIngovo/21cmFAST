"""Evaluate direct 8L prediction on existing Gadi fields, withholding both arms per IC."""

import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from research.pc_transfer_emulator.gadi_campaign.submit import _save

from . import island_static as static
from . import island_static_experiment as experiment
from . import island_static_model as network
from . import island_v3_study as study

SEEDS = (107031, 107097, 107137)
SCHEMA = "static-8L-96-to-384-v1"
MODES = (
    "pool",
    "additive",
    "multiplicative",
    "neighbors_additive",
    "neighbors_multiplicative",
)


def _encode(source: np.ndarray, capacity: np.ndarray, threads: int) -> network.Field:
    maps = static.encode(source, capacity, threads=threads, periods=8, layers=72)
    return network.prepare(
        source, capacity, maps, redshift=6.5, box_len=2.0 * len(source)
    )


def _cache(
    path: Path,
    source: np.ndarray,
    capacity: np.ndarray,
    threads: int,
    *,
    read_only: bool = False,
) -> network.Field:
    """Keep the six reusable, label-free descriptors across interrupted fits."""
    digest = hashlib.sha256(SCHEMA.encode())
    for a in (source, capacity):
        digest.update(np.ascontiguousarray(a, dtype=float).tobytes())
    key = digest.hexdigest()
    if not path.exists():
        if read_only:
            raise FileNotFoundError(path)
        field = _encode(source, capacity, threads)
        experiment._write(path, key=np.array(key), **vars(field))
        return field
    with np.load(path, allow_pickle=False) as data:
        if str(data["key"]) != key:
            raise ValueError(f"Different 8L inputs at {path}")
        field = network.Field(**{k: data[k] for k in network.Field.__annotations__})
    field.energy = float(field.energy)
    field.reserve = float(field.reserve)
    if (
        field.base.shape != capacity.shape
        or field.features.shape != (len(field.ids), network.COLUMNS)
        or not all(np.isfinite(a).all() for a in vars(field).values())
    ):
        raise ValueError(f"Invalid 8L cache at {path}")
    return field


def _fit(samples: list, steps: int = 3000) -> dict:
    """Fit a 384-direction target with a 96-direction source-only encoder."""
    changes = []
    for field, y in samples:
        floor = max(field.energy - 1, 0.0)
        fine = max(0.0, field.energy - 1 + np.mean(field.density * y) - floor)
        base = max(0.0, field.reserve - floor)
        changes.append(
            np.log(
                (fine + study.RESERVE_ATOL_PER_H) / (base + study.RESERVE_ATOL_PER_H)
            )
        )
    head = network.fit([field.training_row(y) for field, y in samples], steps=steps)
    return {
        "schema": SCHEMA,
        "spatial": head["spatial"],
        "neighbors": network.fit_neighbors(
            [network.with_neighbors(f).training_row(y) for f, y in samples],
            steps=max(1, 4 * steps // 3),
        ),
        "inventory": head["inventory"],
        "multiplier": float(np.exp(np.median(changes))),
    }


def _decode(head: dict, field: network.Field, mode: str) -> tuple:
    if head.get("schema") != SCHEMA or mode not in MODES:
        raise ValueError("Invalid 8L model or inventory mode")
    if mode == "pool":
        return network.project(field, field.base, field.reserve)
    if mode.endswith("additive"):
        inv = network.residual(head["inventory"], field)
        reserve = field.reserve + np.mean((inv - field.base) * field.density)
    else:
        floor = max(field.energy - 1, 0.0)
        surplus = max(0.0, field.reserve - floor)
        reserve = floor + max(
            0.0,
            head["multiplier"] * (surplus + study.RESERVE_ATOL_PER_H)
            - study.RESERVE_ATOL_PER_H,
        )
    raw = (
        network.residual(head["neighbors"], network.with_neighbors(field))
        if mode.startswith("neighbors_")
        else network.residual(head["spatial"], field)
    )
    return network.project(field, raw, reserve)


def predict(
    head: dict, source: np.ndarray, capacity: np.ndarray, *, mode: str, threads: int = 1
) -> tuple:
    """Apply one experimental L256 z=6.5 fold at fixed 8L path length."""
    if source.shape != (128,) * 3 or head.get("schema") != SCHEMA or mode not in MODES:
        raise ValueError("Expected an L256 8L fold and a supported inventory mode")
    return _decode(head, _encode(source, capacity, threads), mode)


def _evaluate(head: dict, field: network.Field, case: tuple, mode: str) -> tuple:
    s, c, coarse, fine = case
    pred, audit = _decode(head, field, mode)
    atoms = float(c.sum(dtype=np.longdouble))
    photons = float(s.sum(dtype=np.longdouble))
    reference = max(0.0, photons - float(np.sum((1.0 - fine) * c, dtype=np.longdouble)))
    row = study.assess(
        pred,
        fine,
        coarse,
        s,
        c,
        6.5,
        len(c) * 2.0,
        {"predicted_unabsorbed": atoms * audit["reserve"]},
        reference,
    )
    row["onset"] = audit
    row["gates"]["onset"] = audit["onset_stopped"]
    row["scientific_pass"] = all(row["gates"].values())
    return pred, row


def _summary(row: dict) -> dict:
    power = row["power"]
    primary = [q for q in power["bins"] if q["primary"]]

    def maximum(key: str) -> float | None:
        return max((abs(q[key]) for q in primary if q[key] is not None), default=None)

    return {
        "mae": row["mae"],
        "grid": row["mask"],
        "gates": row["gates"],
        "false_islands": row["islands"]["false_islands"],
        "missed_islands": row["islands"]["missed_islands"],
        "stable_island_recall": row["islands"]["stable_island_recall"],
        "primary_pass": power["primary_pass"],
        "primary_raw_max": maximum("signed_raw"),
        "primary_normalized_max": maximum("signed_normalized"),
        "reserve_error_per_H": row["reserve_error_per_H"],
        "relative_photon_residual": row["relative_photon_residual"],
        "coeval_pass": row["scientific_pass"],
        "onset": row["onset"],
    }


def _responses(pair: dict) -> dict:
    result = {}
    for key, reference in (
        ("mean_xhi", "reference_xhi"),
        ("mass_xhi", "reference_mass_xhi"),
    ):
        ref = 100 * (pair["rising"][reference] - pair["falling"][reference])
        pred = 100 * (pair["rising"][key] - pair["falling"][key])
        result[key] = {
            "reference_pp": ref,
            "prediction_pp": pred,
            "error_pp": pred - ref,
            "amplitude_pass": abs(pred - ref) <= 1.0,
            "sign_resolved": abs(ref) >= 1.0,
        }
    return result


def run(work: Path, cases: dict, *, threads: int) -> None:
    """Encode once, then hold out one seed and both slopes for each 384 fit."""
    keys = [(seed, arm) for seed in SEEDS for arm in experiment.ARMS]
    if set(cases) != set(keys) or not 1 <= threads <= 32:
        raise ValueError("Need three paired 8L fields and a valid CPU count")
    start = perf_counter()
    static._compile()
    workers = min(2, threads)

    def load(key: tuple) -> network.Field:
        seed, arm = key
        path = work / f"features_{seed}_{arm}.npz"
        field = _cache(path, *cases[key][:2], threads // workers)
        sys.stdout.write(
            f"Encoded {seed} {arm} in {len(field.history)} layers, final change {field.history[-1]:.3g}\n"
        )
        return field

    with ThreadPoolExecutor(max_workers=workers) as pool:
        states = dict(zip(keys, pool.map(load, keys), strict=True))
    encoded = perf_counter()

    def fold(seed: int) -> dict:
        train = [k for k in keys if k[0] != seed]
        head = _fit([(states[k], cases[k][3]) for k in train])
        head["training_seeds"] = sorted({k[0] for k in train})
        _save(work / f"model_except_{seed}.json", head)
        scores = {}
        for mode in MODES:
            pair = {}
            for arm in experiment.ARMS:
                k = (seed, arm)
                x, row = _evaluate(head, states[k], cases[k], mode)
                pair[arm] = row
                label = f"{seed}_{arm}_{mode}"
                experiment._write(work / f"{label}.npz", xHI=x)
                _save(work / f"{label}.json", row)
            scores[mode] = {
                "fields": {arm: _summary(row) for arm, row in pair.items()},
                "response": _responses(pair),
            }
        return scores

    with ThreadPoolExecutor(max_workers=min(3, threads)) as pool:
        results = dict(zip(map(str, SEEDS), pool.map(fold, SEEDS), strict=True))
    summary = {
        "schema": SCHEMA,
        "complete": True,
        "periods": 8,
        "encoder_directions": 96,
        "reference_directions": 384,
        "teacher_doses": 32,
        "redshift": 6.5,
        "encoding_seconds": encoded - start,
        "fit_and_evaluation_seconds": perf_counter() - encoded,
        "folds": results,
        "all_training_encodings_converged": all(
            bool(f.history[-1] < 2.0e-7) for f in states.values()
        ),
        "full_release_passed": False,
    }
    _save(work / "summary.json", summary)
