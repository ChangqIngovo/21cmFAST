"""Validate static arrival-order proposals on held-out pairs at 8L."""

import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from . import island_cached_study as study
from . import island_crossing_report as crossing
from . import island_ordered as ordered
from . import island_ordered_study as source
from . import island_priority as priority
from . import island_priority_model as model
from . import island_static_experiment as experiment
from . import island_static_model as network
from . import island_static_transfer as transfer
from . import island_topology_report as report
from . import island_topology_study as prev

_CACHE_SCHEMA = "priority-proposal-v4"
_VIEWS = (
    ("priority", source.model.FRACTION, 0.0),
    ("weak", 0.03, 0.0),
    ("finite", 0.03, priority.DEPTH),
    ("chord", 0.03, priority.DEPTH),
)


def _workers(cells: int, donors: int, threads: int) -> int:
    """Reserve 16 GiB of the PBS allocation for inputs, states and output maps."""
    per_field = 128 * (cells + donors * 384 // 7) + 2 * 2**30
    return max(1, min(threads, 6, (48 * 2**30) // per_field))


def _proposal(
    path: Path,
    s: np.ndarray,
    c: np.ndarray,
    field: network.Field,
    fraction: float,
    depth: float = 0.0,
    chord: bool = False,
) -> tuple:
    """Bind the raw proposal to the exact source, geometry and donor cut."""
    s, c = (np.ascontiguousarray(a, dtype=float) for a in (s, c))
    replay = fraction == source.model.FRACTION
    version = (
        _CACHE_SCHEMA,
        ordered.EXTENDED_SCHEMA,
        fraction,
        depth,
        chord,
        384,
        8,
        6.5,
        c.shape,
    )
    digest = hashlib.sha256(repr(version).encode())
    for a in (s, c):
        digest.update(a)
    if replay:
        digest.update(np.ascontiguousarray(field.base, dtype=float))
        digest.update(np.ascontiguousarray(field.upper, dtype=float))
    key = digest.hexdigest()
    hit = path.is_file()
    if hit:
        with np.load(path, allow_pickle=False) as saved:
            if str(saved["key"]) != key:
                raise ValueError(f"Priority input mismatch at {path}")
            x = saved["proposal"]
            seconds = float(saved["seconds"])
            recorded = str(saved["checksum"])
            ledger = {k: float(saved[k]) for k in ("exit_per_H", "raw_defect_per_H")}
    else:
        start = perf_counter()
        ledger = {}
        maps, x = priority.encode(
            s,
            c,
            min_fraction=fraction,
            effective_depth=depth,
            ledger=ledger,
            chord_weighted=chord,
        )
        seconds = perf_counter() - start
        if not 0 <= maps[2][0] < 2e-7:
            raise ValueError(f"Invalid ordered history at {path}")
        if replay:
            # Verify the continuous map before using the separate arrival proposal.
            norm = c.mean()
            base = np.clip(1 - (s / norm + maps[1][0]) / (c / norm), 0, field.upper)
            if not np.allclose(base, field.base, atol=1e-10, rtol=0):
                raise ValueError(f"Ordered replay mismatch at {path}")
    if (
        not np.isfinite(list(ledger.values())).all()
        or not 0 <= ledger["exit_per_H"] <= field.energy + 1e-12
        or x.shape != c.shape
        or x.dtype != np.dtype(float)
        or not np.isfinite(x).all()
        or x.min() < 0
        or x.max() > 1
        or not np.isfinite(seconds)
        or seconds < 0
    ):
        raise ValueError(f"Invalid priority proposal at {path}")
    output = hashlib.sha256(key.encode())
    output.update(np.ascontiguousarray(x))
    output.update(
        np.asarray([ledger["exit_per_H"], ledger["raw_defect_per_H"]], dtype="<f8")
    )
    checksum = output.hexdigest()
    if hit:
        if recorded != checksum:
            raise ValueError(f"Priority checksum mismatch at {path}")
    else:
        experiment._write(
            path,
            key=np.array(key),
            proposal=x,
            checksum=np.array(checksum),
            seconds=np.array(seconds),
            **{k: np.array(v) for k, v in ledger.items()},
        )
    return x, {
        **ledger,
        "from_cache": hit,
        "encoding_seconds": seconds,
        "checksum": checksum,
    }


def _encode_view(
    work: Path,
    cases: dict,
    states: dict,
    threads: int,
    name: str,
    fraction: float,
    depth: float,
) -> dict:
    """Size the concurrent prefix pools independently for each donor cut."""
    start = perf_counter()
    donors = {}
    for key in states:
        s, c = (np.asarray(a, dtype=float) for a in cases[key][:2])
        norm = c.mean()
        donors[key] = int(np.count_nonzero(s / norm > fraction * (c / norm)))
    cells = max(f[384].base.size for f in states.values())
    workers = _workers(cells, max(donors.values()), threads)
    sys.stdout.write(
        f"{name}: {workers} encoders, up to {max(donors.values())} donors per field\n"
    )
    sys.stdout.flush()
    fields = {}
    with ThreadPoolExecutor(max_workers=workers) as pool:
        jobs = {
            key: pool.submit(
                _proposal,
                work / f"proposal_{key[0]}_{key[1]}_{name}.npz",
                *cases[key][:2],
                state[384],
                fraction,
                depth,
                name == "chord",
            )
            for key, state in states.items()
        }
        for key, job in jobs.items():
            states[key][name], stats = job.result()
            if name == "priority":
                states[key]["exit_per_H"] = stats["exit_per_H"]
            fields[f"{key[0]}_{key[1]}"] = {**stats, "donors": donors[key]}
    return {
        "workers": workers,
        "min_fraction": fraction,
        "effective_depth": depth,
        "chord_weighted": name == "chord",
        "fields": fields,
        "wall_seconds": perf_counter() - start,
    }


def run(work: Path, cases: dict, *, cache: Path, refined: Path, threads: int) -> None:
    """Train and score each paired holdout with all arrival-order maps.

    Parameters
    ----------
    work : Path
        Separate output directory for resumable proposals, models and reports.
    cases : dict
        Source, capacity and two references for each native seed and slope.
    cache, refined : Path
        Read-only ordered and refinement campaigns.
    threads : int
        CPU allocation for encoding and cross-validation.
    """
    keys = [(seed, arm) for seed in transfer.SEEDS for arm in experiment.ARMS]
    if set(keys) != set(cases) or not 1 <= threads <= 32:
        raise ValueError("Expected three paired seeds and a valid CPU allocation")
    if any(work.resolve().is_relative_to(p.resolve()) for p in (cache, refined)):
        raise ValueError("Use a separate output directory")
    start = perf_counter()
    parents, archived = prev._parents(cache, refined)

    def load(key: tuple) -> dict:
        state = {}
        for directions in (384, 96):
            path = cache / f"ordered_{key[0]}_{key[1]}_{directions}.npz"
            field, rate, _ = source._state(
                path, *cases[key][:2], directions, read_only=True
            )
            state[directions] = field
            if directions == 384:
                state["rate"] = rate
        return state

    with ThreadPoolExecutor(max_workers=min(3, threads)) as pool:
        states = dict(zip(keys, pool.map(load, keys), strict=True))
    loaded = perf_counter()
    ordered._compile(priority=True)
    encodings = {
        name: _encode_view(work, cases, states, threads, name, cut, depth)
        for name, cut, depth in _VIEWS
    }
    encoded = perf_counter()
    folds = study.cross_validate(
        work, cases, states, model, threads=threads, previous=parents
    )
    replay = prev._replay(folds, archived)
    topology = report.write_report(work, folds)
    margins = prev._margins(work, cases, topology)
    crossings = crossing.write_report(work, cases, model.MODES)
    study.save_summary(
        work,
        {
            "schema": model.SCHEMA,
            "encoder": _CACHE_SCHEMA,
            "cache": str(cache),
            "refined": str(refined),
            "complete": True,
            "redshift": 6.5,
            "periods": 8,
            "encoder_directions": 384,
            "additional_static_directions": 96,
            "reference_directions": 384,
            "teacher_doses": 32,
            "baseline_replay": replay,
            "encodings": encodings,
            "by_slope": prev.previous._by_slope(work, folds),
            "topology": topology,
            "margins": margins,
            "crossings": crossings,
            "aggregate": study.summarize(folds),
            "folds": folds,
            "load_seconds": loaded - start,
            "encoding_wall_seconds": encoded - loaded,
            "fit_and_evaluation_seconds": perf_counter() - encoded,
            "full_release_passed": False,
        },
    )
