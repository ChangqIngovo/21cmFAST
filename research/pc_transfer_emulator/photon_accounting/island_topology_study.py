"""Cross-validate singleton corrections using two frozen angular encodings."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np

from . import island_cached_study as study
from . import island_ordered_study as source
from . import island_refine_model as parent
from . import island_refine_study as previous
from . import island_static_experiment as experiment
from . import island_static_transfer as transfer
from . import island_topology_model as model
from . import island_topology_report as report
from .island_refine_context import _faces


def _parents(cache: Path, refined: Path) -> tuple:
    """Check lineage and exclude both slopes of the held-out seed at every level."""
    prior, _ = previous._parents(cache)
    meta = json.loads((refined / "summary.json").read_text())
    if (
        meta.get("schema") != parent.SCHEMA
        or meta.get("complete") is not True
        or Path(meta["cache"]).resolve() != cache.resolve()
        or set(meta["folds"]) != set(map(str, transfer.SEEDS))
    ):
        raise ValueError("Wrong refinement summary or angular cache")
    parents = {}
    for seed in transfer.SEEDS:
        head = json.loads((refined / f"model_except_{seed}.json").read_text())
        parent._check(head)
        if (
            head["previous"] != prior[seed]
            or head.get("training_seeds") != prior[seed]["training_seeds"]
        ):
            raise ValueError(f"Incorrect refinement fold for {seed}")
        parents[seed] = head
    return parents, meta["folds"]


def _diagnose(pred: np.ndarray, truth: np.ndarray, baseline: np.ndarray) -> dict:
    """Inspect centre errors and the face responsible for each wrong attachment."""
    ids = np.flatnonzero((pred > 0.9) | (truth > 0.9))
    faces = _faces(ids, len(pred))
    a, b = pred.ravel(), truth.ravel()
    p, t = a[ids] > 0.9, b[ids] > 0.9
    fn, tn = a[faces], b[faces]
    ip = p & (fn.max(0) <= 0.9)
    it = t & (tn.max(0) <= 0.9)

    def measure(cells: np.ndarray) -> dict:
        delta = abs(a[cells] - b[cells])
        return {
            "count": len(cells),
            "within_0p02": int((delta <= 0.02).sum()),
            "over_0p1": int((delta > 0.1).sum()),
            "mean_abs_delta": float(delta.mean()) if len(cells) else None,
            "max_abs_delta": float(delta.max()) if len(cells) else None,
        }

    def link(selected: np.ndarray, values: np.ndarray) -> dict:
        # One implicated face per centre, taken in the map with the extra link.
        ix = np.flatnonzero(selected)
        return measure(faces[values[:, ix].argmax(0), ix])

    prior = (baseline > 0.9) != (truth > 0.9)
    current = (pred > 0.9) != (truth > 0.9)
    return {
        "fixed_grids": int((prior & ~current).sum()),
        "new_grid_errors": int((~prior & current).sum()),
        "missed": measure(ids[it & ~p]),
        "false": measure(ids[ip & ~t]),
        "attached": link(it & p & ~ip, fn),
        "detached": link(ip & t & ~it, tn),
    }


def _margins(work: Path, cases: dict, topology: dict) -> dict:
    """Read held-out maps only after all folds have run, checking counts independently."""
    keys = ("missed", "false", "attached", "detached")
    results = {}
    with NamedTemporaryFile("w", dir=work, delete=False) as out:
        out.write(
            "model  fixed_grids  new_grid_errors  missed1  false1  attached1  detached1\n"
        )
        for mode in topology:
            rows = {}
            for (seed, arm), (_, _, _, truth) in cases.items():

                def load(name: str, prefix: str = f"{seed}_{arm}") -> np.ndarray:
                    with np.load(
                        work / f"{prefix}_{name}.npz", allow_pickle=False
                    ) as data:
                        return data["xHI"]

                row = _diagnose(load(mode), truth, load("boundary38"))
                counts = topology[mode]["fields"][str(seed)][arm]
                if any(row[k]["count"] != counts[k + "_1"] for k in keys):
                    raise ValueError(
                        f"Singleton mask disagreement for {seed} {arm} {mode}"
                    )
                rows[f"{seed}_{arm}"] = row
            results[mode] = rows
            fixed, new = (
                sum(r[k] for r in rows.values())
                for k in ("fixed_grids", "new_grid_errors")
            )
            groups = [
                "/".join(
                    str(sum(r[k][m] for r in rows.values()))
                    for m in ("within_0p02", "over_0p1", "count")
                )
                for k in keys
            ]
            out.write(f"{mode}  {fixed}  {new}  " + "  ".join(groups) + "\n")
        out.write(
            "\nEach triple gives |delta xHI| <= 0.02 / > 0.1 / total. "
            "Misses and false islands use the centre. Attachments and detachments use "
            "the most neutral face in the connected map. Grid changes are relative to boundary38.\n"
        )
    Path(out.name).replace(work / "margins.txt")
    return results


def _replay(folds: dict, archive: dict) -> dict:
    """Replay the boundary metrics before publishing the summary."""
    deltas = []
    for seed, scores in folds.items():
        for arm, field in scores["boundary38"]["fields"].items():
            old = archive[seed]["boundary38"]["fields"][arm]
            mae = abs(field["mae"] - old["mae"])
            reserve = abs(field["onset"]["reserve"] - old["onset"]["reserve"])
            if not (mae <= 5e-8 and reserve <= 1e-12):
                raise ValueError(f"Boundary replay mismatch at {seed} {arm}")
            deltas.append((mae, reserve))
    return {
        "fields": len(deltas),
        "max_abs_mae_change": max(d[0] for d in deltas),
        "max_abs_reserve_change_per_H": max(d[1] for d in deltas),
    }


def run(work: Path, cases: dict, *, cache: Path, refined: Path, threads: int) -> None:
    """Fit the paired topology study in a fresh directory.

    Parameters
    ----------
    work : Path
        New predictions, reports and weights.
    cases : dict
        Native sources, capacities and both angular references by seed and arm.
    cache, refined : Path
        Read-only ordered and refinement campaigns.
    threads : int
        CPU allocation for concurrent reads and independent holdouts.
    """
    keys = [(seed, arm) for seed in transfer.SEEDS for arm in experiment.ARMS]
    if set(keys) != set(cases) or not 1 <= threads <= 32:
        raise ValueError("Expected three paired seeds and a valid CPU allocation")
    if any(work.resolve().is_relative_to(p.resolve()) for p in (cache, refined)):
        raise ValueError("Use a separate output directory")
    start = perf_counter()
    parents, archived = _parents(cache, refined)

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
    folds = study.cross_validate(
        work, cases, states, model, threads=threads, previous=parents
    )
    replay = _replay(folds, archived)
    topology = report.write_report(work, folds)
    margins = _margins(work, cases, topology)
    study.save_summary(
        work,
        {
            "schema": model.SCHEMA,
            "cache": str(cache),
            "refined": str(refined),
            "complete": True,
            "redshift": 6.5,
            "periods": 8,
            "encoder_directions": 384,
            "additional_static_directions": 96,
            "dual_modes": list(model.DUAL),
            "reference_directions": 384,
            "teacher_doses": 32,
            "baseline_replay": replay,
            "by_slope": previous._by_slope(work, folds),
            "topology": topology,
            "margins": margins,
            "aggregate": study.summarize(folds),
            "folds": folds,
            "load_seconds": loaded - start,
            "fit_and_evaluation_seconds": perf_counter() - loaded,
            "full_release_passed": False,
        },
    )
