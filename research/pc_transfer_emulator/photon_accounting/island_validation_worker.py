"""Run paired physical L256 predictions and independently compute their labels."""

import hashlib
import json
import multiprocessing
import os
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import perf_counter

import numpy as np

from . import island_validation_data as data
from . import island_validation_infer as infer
from . import island_validation_score as score

_BOX = 256.0
_N = 128


def _digest(x: np.ndarray) -> str:
    return hashlib.sha256(np.ascontiguousarray(x)).hexdigest()


def _predict(path: Path, identity: dict, s: np.ndarray, c: np.ndarray) -> None:
    """Accept source, capacity and input provenance only, in a fresh process."""
    result = infer.predict_all(
        s, c, redshift=identity["z"], box_len=identity["box_len"]
    )
    values = {k: x for k, (x, _) in result.items()}
    record = {
        "identity": identity,
        "sha256": {k: _digest(x) for k, x in values.items()},
        "audit": {k: v for k, (_, v) in result.items()},
    }
    header = json.dumps(record, sort_keys=True, allow_nan=False)
    with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            np.savez(
                stream,
                header=header,
                digest=hashlib.sha256(header.encode()).hexdigest(),
                **values,
            )
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    tmp.replace(path)


def _read(path: Path, identity: dict) -> dict:
    with np.load(path, allow_pickle=False) as arrays:
        header = str(arrays["header"])
        record = json.loads(header)
        if (
            record["identity"] != identity
            or str(arrays["digest"]) != hashlib.sha256(header.encode()).hexdigest()
            or set(record["audit"]) != set(infer.MODES)
        ):
            raise ValueError(f"Stale or damaged forecast {path}")
        result = {}
        for mode in infer.MODES:
            x = arrays[mode]
            if x.shape != (_N,) * 3 or _digest(x) != record["sha256"][mode]:
                raise ValueError(f"Invalid forecast: {path}, {mode}")
            result[mode] = x, record["audit"][mode]
        return result


def _labels(work: Path, plan: dict, inputs: tuple, threads: int, futures: dict) -> dict:
    s, c, meta = inputs
    seed, z, arm = meta["seed"], meta["z"], meta["arm"]
    spec = {"96": (8, 96, 32), "384": (8, 384, 32)}
    if z in (6.4, 6.5):
        spec.update({f"path96_{p}L": (p, 96, 32) for p in (1, 2, 3, 4, 6)})
        spec.update(path384_1L=(1, 384, 32), dose64_1L=(1, 96, 64))
    labels = {}
    for k, (periods, directions, doses) in spec.items():
        for task in futures.values():
            if task.done():
                task.result()
        start = perf_counter()
        x, reserve, audit = data.reference(
            work,
            plan,
            seed,
            z,
            arm,
            directions,
            s,
            c,
            meta,
            threads,
            periods=periods,
            doses=doses,
            cached_only=False,
        )
        audit["elapsed_seconds"] = perf_counter() - start
        labels[k] = (x, reserve, audit)
    if z == 6.5 and "study" in plan:
        start = perf_counter()
        anchor = data.fine_anchor(plan, seed, z, arm, s, c, meta)
        if anchor is not None:
            anchor[2]["elapsed_seconds"] = perf_counter() - start
            labels["1536"] = anchor
    return labels


def _measure(inputs: tuple, forecasts: dict, labels: dict) -> dict:
    s, c, meta = inputs
    rows = {}

    def measure(
        name: str, forecast: tuple, coarse: str = "96", fine: str = "384"
    ) -> None:
        x, audit = forecast
        row = score.field(
            x,
            audit,
            s,
            c,
            labels[coarse][0],
            labels[fine][0],
            redshift=meta["z"],
            box_len=_BOX,
            reference_unabsorbed=labels[fine][1],
        )
        rows[name] = {**row, "seconds": audit.get("seconds")}

    def control(key: str) -> tuple:
        x, _, info = labels[key]
        return x, {
            "reserve": info["reserve_per_H"],
            "onset_applicable": False,
            "onset_stopped": True,
            "relative_photon_residual": info["relative_photon_residual"],
            "seconds": None if info["cached"] else info["elapsed_seconds"],
        }

    for key, forecast in forecasts.items():
        measure(key, forecast)
    for key in labels:
        if key not in ("384", "1536"):
            measure("native96" if key == "96" else key, control(key))
    if "1536" in labels:
        for key, forecast in forecasts.items():
            measure(key + "_vs1536", forecast, "384", "1536")
        measure("native384_vs1536", control("384"), "384", "1536")
    return rows


def physical_pair(work: Path, plan: dict, case: str, threads: int) -> dict:
    """Evaluate both arms against their own native angular hierarchy.

    Parameters
    ----------
    work : Path
        Revision-specific campaign root.
    plan : dict
        Pinned paths and case matrix.
    case : str
        Physical pair identifier.
    threads : int
        Total allocation. Two CPUs are reserved for serial forecasts while
        the remaining OpenMP team computes the two independent references.

    Returns
    -------
    dict
        Per-arm scores, paired responses, input hashes and reference receipts.
    """
    seed, z = plan["physical"][case]
    inputs = {a: data.inputs(plan, seed, z, a) for a in data.ARMS}
    data.check_pair(*(v[2] for v in inputs.values()))
    if threads < 3 or any(
        s.shape != (_N,) * 3 or c.shape != s.shape for s, c, _ in inputs.values()
    ):
        raise ValueError("Expected L256 geometry and at least three cores")
    paths = {arm: work / "predictions" / f"{case}_{arm}.npz" for arm in inputs}
    identities = {
        a: {
            "revision": plan["revision"],
            "box_len": _BOX,
            "z": z,
            "seed": seed,
            "arm": a,
            "source": _digest(s),
            "capacity": _digest(c),
            "weights": infer.SHA256,
        }
        for a, (s, c, _) in inputs.items()
    }
    forecasts = {}
    futures = {}
    references = {}
    # Spawn avoids inheriting an initialized native OpenMP runtime.
    with ProcessPoolExecutor(
        max_workers=2, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for a, (s, c, _) in inputs.items():
            if paths[a].exists():
                forecasts[a] = _read(paths[a], identities[a])
            else:
                futures[a] = pool.submit(_predict, paths[a], identities[a], s, c)
        for arm, entry in inputs.items():
            references[arm] = _labels(work, plan, entry, threads - 2, futures)
        for arm, future in futures.items():
            future.result()
            forecasts[arm] = _read(paths[arm], identities[arm])
    # ES supplies an independent field but no transfer ledger. The zero
    # reserve convention exposes its ionization-versus-emission imbalance.
    for arm, (_, _, meta) in inputs.items():
        forecasts[arm]["stockES"] = (
            data.stock_es(plan, meta),
            {
                "reserve": 0.0,
                "inventory_assumed_zero": True,
                "onset_applicable": False,
                "onset_stopped": False,
            },
        )
    rows = {a: _measure(inputs[a], forecasts[a], references[a]) for a in inputs}
    models = {}
    for name in rows["falling"]:
        if name not in rows["rising"]:
            continue
        fields = {a: rows[a][name] for a in inputs}
        models[name] = {"fields": fields, "response": score.pair(**fields)}
    extra = {
        a: {k: v for k, v in row.items() if k not in models} for a, row in rows.items()
    }
    return {
        "case": case,
        "group": "L256",
        "models": models,
        "unpaired_controls": extra,
        "metadata": {
            "seed": seed,
            "redshift": z,
            "box_len": _BOX,
            "dimension": _N,
            "inputs": {a: v[2] for a, v in inputs.items()},
            "references": {
                a: {k: v[2] for k, v in refs.items()} for a, refs in references.items()
            },
        },
    }
