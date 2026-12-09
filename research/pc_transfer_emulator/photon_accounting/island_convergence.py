"""Track the original neutral island through refinement of the angular quadrature."""

import fcntl
import itertools
import json
from collections.abc import Iterable
from pathlib import Path

import numpy as np

from . import angular_check, angular_checkpoint
from .angular_xhi_islands import focus_island
from .angular_xhi_metrics import region_stats
from .final_teacher_check import SLOPE_TOLERANCE_PP, SLOPES, _read, write
from .island_refine_worker import CASES, DIRECTIONS, FOCUS_CASE, VARIANT
from .path_scan_report import _field_change_5pct, _record, _slope_response

ORDERS = (96, 384, DIRECTIONS)
STEPS = tuple(itertools.pairwise(ORDERS))


def _folders(work: Path, angular: Path, name: str) -> tuple[dict, Path, Path]:
    manifest = json.loads((angular / "campaign.json").read_text())
    scan = Path(manifest["scan"])
    if (manifest["commit"], manifest["scan_commit"], scan.name) != (
        angular.name,
        angular_check.SCAN_COMMIT,
        angular_check.SCAN_COMMIT,
    ):
        raise ValueError(f"Unexpected parent angular archive at {angular}")
    case = CASES[name]
    middle = next(key for key, value in angular_check.CASES.items() if value == case)
    return (
        {
            96: angular_check.baseline_folder(scan, *case),
            384: angular / middle,
            DIRECTIONS: work / name,
        },
        scan,
        Path(manifest["matched"]),
    )


def load_case_fields(work: Path, angular: Path, name: str) -> tuple[dict, dict, dict]:
    """Restore the three final checkpoint fields on the original native grid.

    Parameters
    ----------
    work, angular : Path
        New refinement and completed parent angular campaign directories.
    name : str
        New refinement case name.

    Returns
    -------
    tuple
        Neutral fields keyed by direction count, fingerprinted native input
        arrays, and signed transport results keyed by direction count.
    """
    case = CASES[name]
    folders, scan, matched = _folders(work, angular, name)
    x96, x384 = angular_checkpoint.load_pair(
        angular, scan, matched, folders[384].name, case
    )
    rows = {d: _read(folders[d] / "result.json") for d in (96, 384)}
    high = _record(
        (*case, angular_check.PERIODS), folders[DIRECTIONS], directions=DIRECTIONS
    )
    old, new = rows[384]["identity"], high["identity"]
    controls = (
        "arrays",
        "archive_sha256",
        "ic_sha256",
        "target_archive_sha256",
        "kernel",
        "periodic_storage",
    )
    if new["variant"] != VARIANT or any(old[k] != new[k] for k in controls):
        raise ValueError(f"Transport controls changed at {folders[DIRECTIONS]}")
    seed, z, slope = case
    folder = matched / "native" / f"fid_{slope}" / f"seed{seed}" / f"z{z:g}"
    native = angular_checkpoint._load(
        folder / "native.npz", {"array_sha256": old["arrays"]}
    )
    c = native["c"]
    xhigh = angular_checkpoint._neutral(
        folders[DIRECTIONS],
        high,
        c,
        float(c.sum(dtype=np.longdouble)),
        float(native["s"].sum(dtype=np.longdouble)),
    )
    rows[DIRECTIONS] = high
    return {96: x96, 384: x384, DIRECTIONS: xhigh}, native, rows


def _steps(values: dict) -> dict:
    steps = []
    for base, fine in STEPS:
        stats = region_stats(values[base], values[fine])
        steps.append(
            {
                "reference_directions": base,
                "refined_directions": fine,
                "mean_reference": stats["x96"]["mean"],
                "mean_refined": stats["x384"]["mean"],
                "mean_signed_change": stats["bias_384_minus_96"],
                "mae": stats["mean_abs_delta"],
                "rms": stats["rms_delta"],
                "abs_delta_p50": stats["abs_delta_p50"],
                "abs_delta_p95": stats["abs_delta_p95"],
                "abs_delta_max": stats["abs_delta_max"],
                "abs_delta_histogram": stats["abs_delta_histogram"],
            }
        )
    previous, current = (s["mae"] for s in steps)
    return {
        "steps": steps,
        "mae_change_ratio": current / previous if previous else None,
    }


def _track(fields: dict, angular: Path) -> dict:
    # The selection depends only on the first two runs, including for a disappearance.
    original = focus_island(fields[96], fields[384])
    prior = angular / "angular_xhi" / "island_107097_rising.json"
    saved = json.loads(prior.read_text()) if prior.is_file() else None
    result = {
        k: original[k] for k in ("member_count", "largest_tie_count", "anchor_ijk")
    }
    result["archived_coordinates_verified"] = saved is not None
    for region in ("island", "shell"):
        cells = original[region]["cells"] if original[region] is not None else []
        coords = [r["ijk"] for r in cells]
        if saved is not None:
            saved_cells = saved[region]["cells"] if saved[region] is not None else []
            if sorted(coords) != sorted(r["ijk"] for r in saved_cells):
                raise ValueError(f"Original {region} coordinates differ from {prior}")
        indices = tuple(np.asarray(coords, dtype=np.intp).reshape(-1, 3).T)
        data = {d: field[indices] for d, field in fields.items()}
        result[region] = {
            **_steps(data),
            "strong_neutral_cells_by_directions": {
                d: int(np.count_nonzero(v > 0.9)) for d, v in data.items()
            },
            "cells": [
                {"ijk": ijk, **{f"xHI_{d}": float(v[i]) for d, v in data.items()}}
                for i, ijk in enumerate(coords)
            ],
        }
    return result


def _field_report(work: Path, folders: dict, fields: dict, rows: dict) -> dict:
    report = _steps(fields)
    for step, (a, b) in zip(report["steps"], STEPS, strict=True):
        step["core_and_power"] = _field_change_5pct(
            work, rows[a], rows[b], (folders[a], folders[b])
        )
        thresholds = []
        for t in (0.85, 0.9, 0.95):
            left, right = fields[a] > t, fields[b] > t
            na, nb = int(left.sum()), int(right.sum())
            shared = int(np.count_nonzero(left & right))
            union = na + nb - shared
            thresholds.append(
                {
                    "threshold": t,
                    "shared_cells": shared,
                    "only_reference_cells": na - shared,
                    "only_refined_cells": nb - shared,
                    "iou": shared / union if union else None,
                    "precision": shared / nb if nb else None,
                    "recall": shared / na if na else None,
                }
            )
        step["threshold_scan"] = thresholds
    old, mid, high = (fields[d] > 0.9 for d in ORDERS)
    report["core_cells_confirmed_at_all_orders"] = int(
        np.count_nonzero(old & mid & high)
    )
    report["core_cells_at_both_finest_orders"] = int(np.count_nonzero(mid & high))
    report["disagreeing_cells_at_two_finest_orders"] = int(
        np.count_nonzero(mid != high)
    )
    report["ledger_by_directions"] = {
        d: {
            k: row[k]
            for k in (
                "emitted_per_H",
                "boundary_per_H",
                "pending_per_H",
                "relative_photon_residual",
            )
        }
        for d, row in rows.items()
    }
    return report


def write_convergence(work: Path, angular: Path, cases: Iterable[str]) -> dict:
    """Publish field, fixed-island and paired slope comparisons for finished cases.

    Parameters
    ----------
    work, angular : Path
        Refinement campaign and original 384-direction campaign.
    cases : iterable of str
        Cases in the submitted design. The focus-only run has one case.

    Returns
    -------
    dict
        Requested coverage, continuous differences, power and mask comparisons,
        and signed rising-minus-falling responses for each available pair.
    """
    cases = list(cases)
    if not cases or len(set(cases)) != len(cases) or set(cases) - CASES.keys():
        raise ValueError("Expected distinct refinement cases from the design")
    with (work / "convergence.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        missing, comparisons, receipts = [], [], {}
        focus = None
        for name in cases:
            if not (work / name / "result.json").is_file():
                missing.append(name)
                continue
            fields, _, rows = load_case_fields(work, angular, name)
            folders, _, _ = _folders(work, angular, name)
            seed, z, slope = CASES[name]
            receipts[seed, slope] = rows
            comparisons.append(
                {
                    "seed": seed,
                    "redshift": z,
                    "slope": slope,
                    **_field_report(work, folders, fields, rows),
                }
            )
            if name == FOCUS_CASE:
                focus = {
                    "seed": seed,
                    "redshift": z,
                    "slope": slope,
                    **_track(fields, angular),
                }
        slopes = []
        for seed in sorted({seed for seed, _ in receipts}):
            if all((seed, slope) in receipts for slope in SLOPES):
                responses = [
                    _slope_response(
                        seed,
                        angular_check.REDSHIFT,
                        angular_check.PERIODS,
                        *(receipts[seed, slope][d] for slope in SLOPES),
                    )
                    for d in ORDERS
                ]
                volume = [r["rising_minus_falling_volume_pp"] for r in responses]
                change = volume[-1] - volume[-2]
                slopes.append(
                    {
                        "seed": seed,
                        "directions": list(ORDERS),
                        "rising_minus_falling_volume_pp": volume,
                        "rising_minus_falling_mass_pp": [
                            r["rising_minus_falling_mass_pp"] for r in responses
                        ],
                        "finest_volume_response_change_pp": change,
                        "volume_slope_pass": abs(change) <= SLOPE_TOLERANCE_PP,
                    }
                )
        report = {
            "work_directory": str(work.resolve()),
            "angular_directory": str(angular.resolve()),
            "directions": list(ORDERS),
            "completed": len(comparisons),
            "expected": len(cases),
            "complete": not missing,
            "missing": missing,
            "fields": comparisons,
            "slopes": slopes,
            "focus": focus,
            "max_relative_photon_residual": max(
                (
                    row["relative_photon_residual"]
                    for rows in receipts.values()
                    for row in rows.values()
                ),
                default=None,
            ),
        }
        write(work / "convergence.json", report)
        return report
