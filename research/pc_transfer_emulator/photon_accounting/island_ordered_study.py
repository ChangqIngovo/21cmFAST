"""Validate static 96/384 controls and paired 384 readouts on native 8L fields."""

import hashlib
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import numpy as np

from . import island_cached_study as study
from . import island_ordered as ordered
from . import island_ordered_model as model
from . import island_static_experiment as experiment
from . import island_static_model as network
from . import island_static_transfer as transfer


def _state(
    path: Path,
    source: np.ndarray,
    capacity: np.ndarray,
    directions: int,
    *,
    read_only: bool = False,
) -> tuple:
    """Load a source-only state. In read-only mode a missing file is fatal."""
    version = (
        ordered.EXTENDED_SCHEMA,
        model.FRACTION,
        directions,
        8,
        6.5,
        capacity.shape,
    )
    digest = hashlib.sha256(repr(version).encode())
    for value in (source, capacity):
        digest.update(np.ascontiguousarray(value, dtype=float).tobytes())
    key = digest.hexdigest()
    if path.is_file():
        with np.load(path, allow_pickle=False) as f:
            if str(f["key"]) != key:
                raise ValueError(f"Ordered input mismatch at {path}")
            field = network.Field(**{k: f[k] for k in network.Field.__annotations__})
            field.energy = float(field.energy)
            field.reserve = float(field.reserve)
            rate = float(f["rate"])
            seconds = float(f["seconds"])
        hit = True
    elif read_only:
        raise FileNotFoundError(path)
    else:
        start = perf_counter()
        if directions == 384:
            field, rate = model.prepare(source, capacity)
        elif directions == 96:
            field = ordered.prepare(
                source, capacity, directions=96, min_fraction=model.FRACTION
            )
            rate = 0.0
        else:
            raise ValueError("Invalid ordered direction count")
        seconds = perf_counter() - start
        hit = False
    ids = field.ids
    if (
        field.features.shape != (ids.size, 34 if directions == 384 else 28)
        or any(
            a.shape != capacity.shape for a in (field.base, field.upper, field.density)
        )
        or ids.ndim != 1
        or ids.dtype.kind not in "iu"
        or (
            ids.size
            and (ids[0] < 0 or ids[-1] >= capacity.size or (ids[1:] <= ids[:-1]).any())
        )
        or not all(np.isfinite(a).all() for a in vars(field).values())
        or field.history.shape != (1,)
        or not 0 <= field.history[0] < 2e-7
        or not np.isfinite([rate, seconds]).all()
        or not 0 <= rate <= field.energy + 1e-10
        or field.reserve < 0
        or np.any(field.density <= 0)
        or np.any(field.base < 0)
        or np.any(field.upper > 1)
        or np.any(field.base > field.upper)
    ):
        raise ValueError(f"Invalid ordered state at {path}")
    if not hit:
        experiment._write(
            path, key=np.array(key), rate=rate, seconds=seconds, **vars(field)
        )
    return (
        field,
        rate,
        {"from_cache": hit, "encoding_seconds": seconds, "active_grids": int(ids.size)},
    )


def run(work: Path, cases: dict, *, threads: int) -> None:
    """Train and score a leave-one-seed-out model for both slopes of each IC.

    Parameters
    ----------
    work : Path
        Separate directory for this revision's descriptors, weights and scores.
    cases : dict
        Native source, capacity and two angular labels for each seed/arm.
    threads : int
        Allocation size. Independent serial heaps run in parallel by field.
    """
    keys = [(seed, arm) for seed in transfer.SEEDS for arm in experiment.ARMS]
    if set(cases) != set(keys) or not 1 <= threads <= 32:
        raise ValueError("Expected three paired seeds and a valid CPU budget")
    start = perf_counter()
    ordered._compile()

    def load(key: tuple) -> tuple:
        name = f"{key[0]}_{key[1]}"
        s, c = cases[key][:2]
        field, rate, stats = _state(work / f"ordered_{name}_384.npz", s, c, 384)
        control, _, baseline = _state(work / f"ordered_{name}_96.npz", s, c, 96)
        sys.stdout.write(f"Encoded {name} with 384 and 96 directions\n")
        return {96: control, 384: field, "rate": rate}, {
            "384": stats,
            "96": baseline,
            "terminal_escape_rate": rate,
        }

    # Even if all 128^3 cells emit, one 384-direction prefix pool takes
    # under 7 GiB. Run directions sequentially within each of six workers.
    with ThreadPoolExecutor(max_workers=min(len(keys), threads)) as pool:
        loaded = dict(zip(keys, pool.map(load, keys), strict=True))
    split = perf_counter()
    states = {k: pair[0] for k, pair in loaded.items()}
    folds = study.cross_validate(work, cases, states, model, threads=threads)
    study.save_summary(
        work,
        {
            "schema": model.SCHEMA,
            "encoder": ordered.EXTENDED_SCHEMA,
            "complete": True,
            "periods": 8,
            "redshift": 6.5,
            "encoder_directions": 384,
            "control_directions": 96,
            "reference_directions": 384,
            "teacher_doses": 32,
            "min_fraction": model.FRACTION,
            "encoding_wall_seconds": split - start,
            "fit_and_evaluation_seconds": perf_counter() - split,
            "encodings": {f"{k[0]}_{k[1]}": pair[1] for k, pair in loaded.items()},
            "aggregate": study.summarize(folds),
            "folds": folds,
            "full_release_passed": False,
        },
    )
