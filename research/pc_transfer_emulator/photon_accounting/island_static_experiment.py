"""Train on rescaled subboxes and compare a frozen 1L model with full-box archives."""

import hashlib
import json
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from research.pc_analytic import packed_reference
from research.pc_transfer_emulator.gadi_campaign.submit import _save

from . import island_static as static
from . import island_static_late as late
from . import island_static_model as network
from .island_score import _islands, _mask_scores
from .island_v3_study import LEDGER_TOL, RESERVE_ATOL_PER_H, RESERVE_RTOL, _power

SEEDS = (107097, 107137)
ARMS = ("falling", "rising")
ENERGIES = (0.96, 1.04, 0.88, 1.12, 0.99, 0.82, 1.20, 1.08)
COUNT = 40


def crop(training: dict, index: int) -> tuple:
    """Build paired native crops at fixed emission per atom, with 2 cMpc cells."""
    if not 0 <= index < COUNT:
        raise ValueError("Unexpected crop number")
    ic = index // 2 % 2
    j = index // 4 % 8
    n = 32 if index < 32 else 64
    source, capacity = training[SEEDS[ic], ARMS[index % 2]]
    if source.shape != (128,) * 3 or capacity.shape != source.shape:
        raise ValueError("Expected full 128-cubed input fields")
    region = tuple(slice(n * k, n * (k + 1)) for k in (j // 4, j // 2 % 2, j % 2))
    s, c = (a[region].astype(float, copy=True, order="C") for a in (source, capacity))
    if not s.mean() > 0:
        raise ValueError("No training photons")
    s *= ENERGIES[(j + 4 * ic) % 8] * c.mean() / s.mean()
    return s, c


def _write(path: Path, **arrays: np.ndarray) -> None:
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
        np.savez(tmp, **arrays)
    Path(tmp.name).replace(path)


def _label(
    path: Path, s: np.ndarray, c: np.ndarray, threads: int, *, redshift: float = 6.5
) -> tuple:
    """Cache only training labels. Bind each to its exact native inputs."""
    key = hashlib.sha256(s.tobytes() + c.tobytes()).hexdigest()
    if not path.exists():
        y, audit = packed_reference.solve(
            s, c, box_len=2.0 * len(c), redshift=redshift, threads=threads
        )
        _write(
            path,
            y=y,
            key=np.array(key),
            audit=np.array(json.dumps(audit)),
            digest=np.array(hashlib.sha256(y.tobytes()).hexdigest()),
        )
    with np.load(path, allow_pickle=False) as a:
        y = a["y"]
        audit = json.loads(str(a["audit"]))
        if (
            str(a["key"]) != key
            or str(a["digest"]) != hashlib.sha256(y.tobytes()).hexdigest()
            or y.shape != c.shape
            or not np.isfinite(y).all()
            or y.min() < 0
            or y.max() > 1
            or not audit["complete"]
            or audit["directions"] != 96
            or audit["exposure_steps"] != 32
            or audit["redshift"] != redshift
            or audit["box_len_cMpc"] != 2.0 * len(c)
            or not 0 <= audit["relative_photon_residual"] <= LEDGER_TOL
        ):
            raise ValueError(f"Invalid training checkpoint {path}")
    return y, audit


def score(x: np.ndarray, y: np.ndarray, d: np.ndarray, box_len: float) -> dict:
    """Compute 1L single-reference scores with no angular stability inference."""
    if (
        x.shape != y.shape
        or x.shape != d.shape
        or any(not np.isfinite(a).all() or a.min() < 0 or a.max() > 1 for a in (x, y))
    ):
        raise ValueError("Invalid reference or prediction")
    y = y.astype(float, copy=False)
    delta = x - y
    p = _power(x, y, d, box_len)
    primary = [q for q in p["bins"] if q["primary"]]

    def maximum(key: str) -> float | None:
        return max((abs(q[key]) for q in primary if q[key] is not None), default=None)

    # The third mask is unused for ordinary object counts. Strip every
    # stability statistic because only one angular order was measured.
    obj = _islands(x > 0.9, y > 0.9, y > 0.9)

    def trim(row: dict) -> dict:
        return {
            k: v
            for k, v in row.items()
            if "stable" not in k
            and k not in ("by_size", "size_distribution")
            and not isinstance(v, (list, dict))
        }

    return {
        "mae": float(abs(delta).mean()),
        "max_abs_delta": float(abs(delta).max()),
        "cells_above_0p1": int((abs(delta) > 0.1).sum()),
        "volume": float(x.mean()),
        "reference_volume": float(y.mean()),
        "mass": float(np.average(x, weights=d)),
        "reference_mass": float(np.average(y, weights=d)),
        "mean_pass": bool(
            abs(delta.mean()) <= 0.001 and abs(np.average(delta, weights=d)) <= 0.001
        ),
        "grid": _mask_scores(x > 0.9, y > 0.9, delta),
        "islands": trim(obj),
        "islands_by_size": [trim(row) for row in obj["by_size"]],
        "primary_raw_max": maximum("signed_raw"),
        "primary_normalized_max": maximum("signed_normalized"),
        "primary_shells": len(primary),
        "primary_pass": bool(primary and p["primary_pass"]),
        "all_raw_max": p["raw_max"],
        "all_normalized_max": p["normalized_max"],
        "all_shells_pass": p["pass"],
    }


def evaluate(
    head: dict,
    field: network.Field,
    y: np.ndarray,
    box_len: float,
    *,
    neighbors: bool = False,
) -> tuple:
    """Audit the projection and the uncalibrated precursor against the same field."""
    x, audit = network.decode(head, field, neighbors=neighbors)
    result = score(x, y, field.density, box_len)
    target = max(0.0, field.energy - 1 + result["reference_mass"])
    audit.update(
        reference_reserve=target,
        reserve_pass=abs(audit["reserve"] - target)
        <= max(RESERVE_ATOL_PER_H, RESERVE_RTOL * target),
        ledger_pass=audit["relative_photon_residual"] <= LEDGER_TOL,
    )
    base = score(field.base, y, field.density, box_len)
    return x, {"audit": audit, "static": base, "learned": result}


def report(rows: dict) -> dict:
    """Compare rising minus falling in percentage points at fixed photon budget."""
    response = {}
    for measure in ("volume", "mass"):

        def difference(key: str) -> float:
            return 100 * (
                rows["rising"]["learned"][key] - rows["falling"]["learned"][key]
            )

        ref = difference("reference_" + measure)
        pred = difference(measure)
        response[measure] = {
            "prediction_pp": pred,
            "reference_pp": ref,
            "error_pp": pred - ref,
            "amplitude_pass": abs(pred - ref) <= 1,
        }
    return {
        "complete": True,
        "schema": network.SCHEMA,
        "training_fields": COUNT,
        "training_seeds": list(SEEDS),
        "validation_seed": 107031,
        "redshift": 6.5,
        "periods": 1,
        "directions": 96,
        "teacher_doses": 32,
        "fields": rows,
        "response": response,
        "angular_stability_tested": False,
        "full_release_passed": False,
    }


def run(output: Path, training: dict, heldout: dict, *, threads: int) -> None:
    """Train in a single PBS allocation, then score both archived arms."""
    if not 1 <= threads <= 32 or set(heldout) != set(ARMS):
        raise ValueError("Missing slope or invalid CPU allocation")
    workers = min(threads, 8)
    per_worker = threads // workers
    start = perf_counter()
    packed_reference._library()
    static._compile()

    def sample(i: int) -> tuple:
        parent = i if i < COUNT else late.EXTRA[i - COUNT][0]
        s, c = crop(training, parent)
        z = 6.5
        if i >= COUNT:
            s *= late.EXTRA[i - COUNT][1] * c.mean() / s.mean()
            z = 6.25
        y, _ = _label(output / f"crop_{i:02d}.npz", s, c, per_worker, redshift=z)
        encoded = static.encode(s, c, threads=per_worker, layers=72)
        field = network.prepare(s, c, encoded, redshift=z, box_len=2.0 * len(c))
        if field.history[-1] >= 2.0e-7:
            raise RuntimeError(f"Training onset did not converge in crop {i}")
        extra = (
            late.augment(field, s, c, encoded)
            if i in late.REUSE or i >= COUNT
            else None
        )
        return field, y, extra, parent // 2 % 2

    with ThreadPoolExecutor(max_workers=workers) as pool:
        raw = list(pool.map(sample, range(COUNT + len(late.EXTRA))))
    rows = [(v[0], v[1]) for v in raw[:COUNT]]
    sparse = [(f, y, ic) for _, y, f, ic in raw if f is not None]

    def train_late(held: int | None) -> dict:
        return late.fit([(f, y) for f, y, ic in sparse if ic != held])

    with ThreadPoolExecutor(max_workers=min(3, threads)) as pool:
        full_late, late0, late1 = pool.map(train_late, (None, 0, 1))
    _save(output / "late_model.json", full_late)
    late_scores = []
    for f, y, ic in sparse:
        predicted, receipt = late.decode((late0, late1)[ic], f)
        result = score(predicted, y, f.density, len(y) * 2.0)
        result.update(
            heldout_seed=SEEDS[ic], side=len(y), energy=f.energy, audit=receipt
        )
        late_scores.append(result)
    _save(output / "late_scores.json", late_scores)

    def train(held: int | None) -> dict:
        fit = [(f, y) for i, (f, y) in enumerate(rows) if i // 2 % 2 != held]
        model = network.fit([f.training_row(y) for f, y in fit])
        model["neighbors"] = network.fit_neighbors(
            [network.with_neighbors(f).training_row(y) for f, y in fit]
        )
        return model

    with ThreadPoolExecutor(max_workers=min(3, threads)) as pool:
        head, first, second = pool.map(train, (None, 0, 1))

    def validate_crop(i: int) -> dict:
        f, y = rows[i]
        excluded = i // 2 % 2
        fold = (first, second)[excluded]
        _, result = evaluate(fold, f, y, 2.0 * len(y))
        other, _ = network.decode(fold, f, neighbors=True)
        result["neighbors"] = score(other, y, f.density, 2.0 * len(y))
        result.update(
            heldout_seed=SEEDS[excluded], arm=ARMS[i % 2], side=len(y), index=i
        )
        return result

    with ThreadPoolExecutor(max_workers=workers) as pool:
        folds = list(pool.map(validate_crop, range(COUNT)))
    _save(output / "crop_scores.json", folds)
    cv = {}
    for variant in ("static", "learned", "neighbors"):
        values = [r[variant] for r in folds]
        cv[variant] = {
            "fields": len(values),
            "mean_mae": float(np.mean([v["mae"] for v in values])),
            "grid_pass": sum(v["grid"]["pass_95pct"] for v in values),
            "all_shells_pass": sum(v["all_shells_pass"] for v in values),
            "missed_islands": sum(v["islands"]["missed_islands"] for v in values),
            "false_islands": sum(v["islands"]["false_islands"] for v in values),
        }

    _save(output / "model.json", head)
    trained = perf_counter()

    def validate(arm: str) -> dict:
        s, c, y = heldout[arm]
        when = perf_counter()
        encoded = static.encode(s, c, threads=min(16, max(1, threads // 2)))
        field = network.prepare(s, c, encoded, redshift=6.5, box_len=256.0)
        timing = perf_counter() - when
        x, result = evaluate(head, field, y, 256.0)
        other, comparison = evaluate(head, field, y, 256.0, neighbors=True)
        result["neighbors"] = comparison["learned"]
        _write(output / f"{arm}.npz", xHI=x, neighbors_xHI=other, history=field.history)
        result["encoder_and_features_seconds"] = timing
        return result

    with ThreadPoolExecutor(max_workers=min(2, threads)) as pool:
        results = dict(zip(ARMS, pool.map(validate, ARMS), strict=True))
    summary = report(results)
    summary["crop_cross_validation"] = cv
    summary["late_development_fields"] = len(sparse)
    summary["late_primary_pass"] = sum(v["primary_pass"] for v in late_scores)
    summary["neighbors_response"] = report(
        {arm: {"learned": r["neighbors"]} for arm, r in results.items()}
    )["response"]
    summary["training_seconds"] = trained - start
    summary["validation_seconds"] = perf_counter() - trained
    _save(output / "summary.json", summary)
