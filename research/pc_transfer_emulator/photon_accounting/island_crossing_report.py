"""Measure singleton threshold distances after held-out forecasts are saved."""

from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from .island_refine_context import _faces

_ARMS = ("falling", "rising")
_KINDS = ("missed_1", "false_1", "stable_missed_1")
_STABLE = ("stable_total", "stable_recovered", "stable_attached")
_METRICS = ("count", "pred_0p02", "pred_0p03", "true_0p02", "both_0p02", "over_0p1")


def _distances(pred: np.ndarray, truth: np.ndarray) -> dict:
    """Count inclusive margin bands separately from the model-reference difference."""
    # Compare endpoints directly to include 0.88 and 0.92 despite cancellation.
    p2 = (pred >= 0.88) & (pred <= 0.92)
    t2 = (truth >= 0.88) & (truth <= 0.92)
    return {
        "count": len(pred),
        "pred_0p02": int(p2.sum()),
        "pred_0p03": int(((pred >= 0.87) & (pred <= 0.93)).sum()),
        "true_0p02": int(t2.sum()),
        "both_0p02": int((p2 & t2).sum()),
        "over_0p1": int((np.abs(pred - truth) > 0.1).sum()),
    }


def _field(pred: np.ndarray, truth: np.ndarray, coarse: np.ndarray) -> dict:
    """Recover singleton masks from periodic neighbours at the same grid centre."""
    if (
        truth.ndim != 3
        or len(set(truth.shape)) != 1
        or not truth.size
        or any(
            a.shape != truth.shape
            or not np.isfinite(a).all()
            or a.min() < 0
            or a.max() > 1
            for a in (pred, truth, coarse)
        )
    ):
        raise ValueError("Expected finite, registered xHI cubes in [0, 1]")
    ids = np.flatnonzero((truth > 0.9) | (pred > 0.9))
    neighbours = _faces(ids, len(truth))

    def singleton(x: np.ndarray) -> np.ndarray:
        return (x.ravel()[ids] > 0.9) & ~(x.ravel()[neighbours] > 0.9).any(0)

    p, t = pred.ravel()[ids], truth.ravel()[ids]
    ip, it = singleton(pred), singleton(truth)
    # With IoU strictly above 1/2 a singleton can match only another singleton.
    stable = it & singleton(coarse)
    masks = {
        "missed_1": it & (p <= 0.9),
        "false_1": ip & (t <= 0.9),
        "stable_missed_1": stable & (p <= 0.9),
    }
    return {
        "stable_total": int(stable.sum()),
        "stable_recovered": int((stable & ip).sum()),
        "stable_attached": int((stable & (p > 0.9) & ~ip).sum()),
        **{k: _distances(p[m], t[m]) for k, m in masks.items()},
    }


def _sum(rows: list[dict]) -> dict:
    return {
        **{k: sum(r[k] for r in rows) for k in _STABLE},
        **{k: {m: sum(r[k][m] for r in rows) for m in _METRICS} for k in _KINDS},
    }


def write_report(work: Path, cases: dict, modes: tuple) -> dict:
    """Audit predicted and reference singleton margins for every slope and model.

    Parameters
    ----------
    work : Path
        Directory holding completed xHI predictions by seed, slope and model.
    cases : dict
        Source, capacity, 96- and 384-direction teachers by seed and slope.
        Only the two teachers enter this held-out measurement.
    modes : tuple
        Names of the saved readouts.

    Returns
    -------
    dict
        Integer counts by model and slope, including pooled counts under both.
        The same diagnostics are published atomically as crossings.txt.
    """
    seeds = sorted({s for s, _ in cases})
    if not seeds or not modes or set(cases) != {(s, a) for s in seeds for a in _ARMS}:
        raise ValueError("Expected models and both slopes for each seed")
    lines = [
        (
            f"{'model':<14} {'slope':>7} {'stable_hit/ref':>14} {'attached':>8}   "
            f"{'miss1':<23}   {'false1':<23}   stable_miss1\n"
        )
    ]
    result = {}
    for mode in modes:
        grouped = {}
        for arm in _ARMS:
            rows = []
            for seed in seeds:
                coarse, truth = cases[seed, arm][2:4]
                path = work / f"{seed}_{arm}_{mode}.npz"
                with np.load(path, allow_pickle=False) as saved:
                    rows.append(_field(saved["xHI"], truth, coarse))
            grouped[arm] = _sum(rows)
        grouped["both"] = _sum(list(grouped.values()))
        result[mode] = grouped
        for arm, row in grouped.items():
            values = ["/".join(str(row[k][m]) for m in _METRICS) for k in _KINDS]
            hits = f"{row['stable_recovered']}/{row['stable_total']}"
            lines.append(
                f"{mode:<14} {arm:>7} {hits:>14} {row['stable_attached']:>8}   "
                f"{values[0]:<23}   {values[1]:<23}   {values[2]}\n"
            )
    lines.append(
        "\nEach group counts total / pred02 / pred03 / true02 / both02 / error_gt_0.1.\n"
        "02 and 03 mean distance to xHI=0.9 at most 0.02 and 0.03. Error is |pred-true|.\n"
        "Stable singleton centres are isolated in both teachers. Attached centres belong "
        "to larger predictions. Stable misses are a subset of miss1.\n"
        "The 0.03 band is descriptive. Changes can exceed it after mass projection.\n"
        "Spectral mixing and neighbouring grids also affect singleton recovery.\n"
    )
    with NamedTemporaryFile("w", dir=work, delete=False) as output:
        output.writelines(lines)
    Path(output.name).replace(work / "crossings.txt")
    return result
