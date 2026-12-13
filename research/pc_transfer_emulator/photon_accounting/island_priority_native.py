"""Score frozen synthetic controls against six native 384-direction fields.

On a compute host, set BLAS and OpenMP threads to one, then run
python -m research.pc_transfer_emulator.photon_accounting.island_priority_native control_model.json OUTPUT --workers 2

Centre crops of the synthetic 32³ source use the same 2 cMpc spacing. Both
concentrations share the density and total yield of their IC. They have no
halo escape-fraction law. The sparse calculation is a second 384-direction
prediction. An island match requires IoU > 0.5 with a native component.
Missed and false islands have zero overlap. There is no 96-direction teacher
to define stable islands.
"""

import argparse
import hashlib
import json
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np

from research.pc_transfer_emulator.gadi_campaign.submit import _save

from . import island_ordered_control as synthetic
from . import island_priority_model as model
from . import island_trajectory_data as trajectory
from . import island_v3_study as metrics

_PANEL = ((160, 16, 0.9551535), (161, 8, 0.92), (162, 8, 0.98))


def _source(ic: int, arm: int, n: int, energy: float) -> tuple:
    cut = slice(16 - n // 2, 16 + n // 2)
    s, c = (a[cut, cut, cut].copy() for a in synthetic._source(ic, arm, energy))
    c /= c.mean()
    s *= energy * c.sum() / s.sum()
    return s, c


def _assess(
    s: np.ndarray, c: np.ndarray, native: dict, sparse: dict, predictions: dict
) -> dict:
    """Apply field diagnostics only. Exclude all two-resolution statistics."""
    truth = native["xhi_stages"][-1]
    other = sparse["xhi_stages"][-1]
    atoms = float(c.sum(dtype=np.longdouble))
    reference = atoms * float(native["unabsorbed_per_H"][-1])
    estimates = {
        "sparse384": (other, {"reserve": sparse["unabsorbed_per_H"][-1]}),
        **predictions,
    }
    result = {}
    for name, (x, audit) in estimates.items():
        # The common scorer accepts a second map. No gate depending on it is retained.
        row = metrics.assess(
            x,
            truth,
            other,
            s,
            c,
            6.5,
            2.0 * len(c),
            {"predicted_unabsorbed": atoms * float(audit["reserve"])},
            reference,
        )
        result[name] = {
            "mae": row["mae"],
            "max_abs_delta": row["worst_grid"]["abs_delta"],
            "grid": row["mask"],
            **{
                k: row["islands"][k]
                for k in (
                    "teacher_islands",
                    "missed_islands",
                    "false_islands",
                    "matched_iou_gt_half",
                )
            },
            "raw_max": row["power"]["raw_max"],
            "normalized_max": row["power"]["normalized_max"],
            "reserve_error_per_H": row["reserve_error_per_H"],
            "relative_photon_residual": row["relative_photon_residual"],
            "gates": {k: v for k, v in row["gates"].items() if k != "objects"},
        }
    return result


def _case(key: tuple, *, head: dict, work: Path) -> dict:
    ic, arm, n, energy = key
    s, c = _source(*key)
    t0 = perf_counter()
    predictions = model.predict_all(head, model.prepare(s, c))
    if predictions.keys() != set(model.MODES):
        raise ValueError("Unexpected prediction modes")
    t1 = perf_counter()
    cfg = {"directions": 384, "box_len": 2.0 * n, "redshift": 6.5, "periods": 8}
    native = trajectory.native_trajectory(
        s, c, work=work / f"native_{ic}_{arm}", threads=1, **cfg
    )
    t2 = perf_counter()
    sparse = trajectory.sparse_trajectory(s, c, stages=(0, 32), **cfg)
    return {
        "ic": ic,
        "concentration": arm,
        "dimension": n,
        "yield_per_H": energy,
        "source_sha256": hashlib.sha256(s).hexdigest(),
        "capacity_sha256": hashlib.sha256(c).hexdigest(),
        "native_xhi_sha256": hashlib.sha256(native["xhi_stages"][-1]).hexdigest(),
        "sparse_xhi_sha256": hashlib.sha256(sparse["xhi_stages"][-1]).hexdigest(),
        "seconds": {
            "all_models": t1 - t0,
            "native": t2 - t1,
            "sparse": perf_counter() - t2,
        },
        "scores": _assess(s, c, native, sparse, predictions),
    }


def _aggregate(rows: list) -> dict:
    cells = sum(r["grid"]["cells"] for r in rows)
    return {
        "fields": len(rows),
        "cells": cells,
        "mean_mae": float(np.mean([r["mae"] for r in rows])),
        "voxel_mae": sum(r["mae"] * r["grid"]["cells"] for r in rows) / cells,
        "grid_errors": sum(r["grid"]["fp"] + r["grid"]["fn"] for r in rows),
        **{
            k: sum(r[k] for r in rows)
            for k in (
                "teacher_islands",
                "missed_islands",
                "false_islands",
                "matched_iou_gt_half",
            )
        },
        **{
            k: max((r[k] for r in rows if r[k] is not None), default=None)
            for k in ("raw_max", "normalized_max", "relative_photon_residual")
        },
        "gate_passes": {k: sum(r["gates"][k] for r in rows) for k in rows[0]["gates"]},
    }


def run(control_model: Path, work: Path, *, workers: int = 2) -> None:
    """Score one frozen model on six paired inputs without fitting any weights.

    Parameters
    ----------
    control_model : Path
        Current-schema control_model.json from island_priority_control.
    work : Path
        Empty destination for native checkpoints, overview.txt and summary.json.
    workers : int
        Number of independent single-threaded jobs on this compute host.
    """
    if not 1 <= workers <= 6:
        raise ValueError("Use one to six workers")
    data = control_model.read_bytes()
    head = json.loads(data)
    if head.get("schema") != model.SCHEMA:
        raise ValueError("Wrong priority model schema")
    work.mkdir(parents=True, exist_ok=True)
    if any(work.iterdir()):
        raise ValueError("Select an empty output directory")
    keys = [(i, j, n, e) for i, n, e in _PANEL for j in (-1, 1)]
    with ProcessPoolExecutor(max_workers=workers) as pool:
        fields = list(pool.map(partial(_case, head=head, work=work), keys))
    aggregate = {
        name: _aggregate([f["scores"][name] for f in fields])
        for name in ("sparse384", *model.MODES)
    }

    def pct(x: float | None) -> str:
        return "-" if x is None else f"{100 * x:.4f}"

    with (work / "overview.txt").open("w") as out:
        out.write(
            "model mean_MAE voxel_MAE grid_errors missed false matched/native "
            "worst_PS% worst_norm% grid_ok power_ok reserve_ok\n"
        )
        for name, row in aggregate.items():
            out.write(
                f"{name} {row['mean_mae']:.8g} {row['voxel_mae']:.8g} {row['grid_errors']} "
                f"{row['missed_islands']} {row['false_islands']} "
                f"{row['matched_iou_gt_half']}/{row['teacher_islands']} "
                f"{pct(row['raw_max'])} {pct(row['normalized_max'])} {row['gate_passes']['grid']} "
                f"{row['gate_passes']['power']} {row['gate_passes']['reserve']}\n"
            )
    _save(
        work / "summary.json",
        {
            "schema": "synthetic-priority-native-v1",
            "model_schema": model.SCHEMA,
            "model_sha256": hashlib.sha256(data).hexdigest(),
            "complete": True,
            "full_release_passed": False,
            "reference": "native_trajectory",
            "directions": 384,
            "periods": 8,
            "teacher_doses": 32,
            "redshift": 6.5,
            "cell_size_cMpc": 2.0,
            "xhi_threshold": 0.9,
            "scope": "Synthetic centre crops with two concentrations per IC. No physical slope or stable-island gate.",
            "fields": fields,
            "aggregate": aggregate,
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("control_model", type=Path)
    parser.add_argument("work", type=Path)
    parser.add_argument("--workers", type=int, default=2)
    args = parser.parse_args()
    run(args.control_model, args.work, workers=args.workers)
