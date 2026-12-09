"""Fit on prospective seeds, lock the validation choice, and score blind neutral islands."""

import hashlib
import json
import os
import sys
from pathlib import Path

import numpy as np

from research.pc_transfer_emulator.validated.run import archive, write

from . import island_emulator as emulator
from .angular_xhi_metrics import region_stats
from .final_teacher_check import SLOPE_TOLERANCE_PP, SLOPES, _checksum, _digest
from .island_convergence import load_case_fields, write_convergence
from .island_prospective import (
    STUDY_CASES,
    audit_prospective_splits,
    load_prospective,
    prospective_name,
    read_prospective,
)
from .island_refine_worker import FOCUS_CASE
from .island_score import score_fields
from .pretraining_audit import SPLITS


def _cached_frozen(
    path: Path,
    source: np.ndarray,
    capacity: np.ndarray,
    threads: int,
    *,
    read_only: Path | None = None,
) -> tuple:
    signature = _checksum(
        {
            "model": emulator.FROZEN_SHA256,
            "s": _digest(source),
            "c": _digest(capacity),
            "threads": threads,
            "redshift": 6.5,
            "box_cMpc": 256.0,
        }
    )
    for candidate in (path, read_only):
        if candidate is None or not candidate.exists():
            continue
        with np.load(candidate, allow_pickle=False) as cache:
            if str(cache["inputs"]) == signature:
                field, reserve = cache["xHI"], float(cache["reserve"])
                if str(cache["receipt"]) == _checksum([_digest(field), reserve]):
                    return field, reserve
    field, reserve = emulator.frozen(source, capacity, threads=threads)
    archive(
        path,
        inputs=signature,
        xHI=field,
        reserve=reserve,
        receipt=_checksum([_digest(field), reserve]),
    )
    return field, reserve


def _samples(work: Path, split: str, threads: int, *, cache_dir: Path | None = None):
    coarse, fine = (384, 1536) if split == "blind" else (96, 384)
    for seed in SPLITS[split]:
        for slope in SLOPES:
            low = prospective_name(seed, slope, coarse)
            high = prospective_name(seed, slope, fine)
            _, check = load_prospective(work, low)
            native, ref = load_prospective(work, high)
            row = read_prospective(work, high)
            source, capacity = native["s"], native["c"]
            name = f"seed{seed}_{slope}.npz"
            previous = work / "frozen_cache" / name
            path = previous if cache_dir is None else cache_dir / name
            prior, reserve = _cached_frozen(
                path,
                source,
                capacity,
                threads,
                read_only=previous if cache_dir is not None else None,
            )
            yield slope, (seed, source, capacity, prior, reserve, ref, check), row


def _evaluate(
    work: Path, split: str, model: dict, variants: tuple, threads: int
) -> list:
    rows = []
    for slope, sample, row in _samples(work, split, threads):
        seed, s, c, frozen, reserve, ref, check = sample
        # Use the same finer reference for the teacher and emulator discrepancies.
        step = score_fields(check, ref, check, c)
        teacher_step = {k: step[k] for k in ("mae", "mask", "power")}
        for variant in variants:
            field, audit = emulator.predict(model, variant, s, c, frozen, reserve)
            score = score_fields(field, ref, check, c)
            atoms = float(c.sum(dtype=np.longdouble))
            rows.append(
                {
                    "seed": seed,
                    "slope": slope,
                    "variant": variant,
                    "score": score,
                    "audit": audit,
                    "teacher_step": teacher_step,
                    "mae_to_coarser_teacher": float(np.abs(field - check).mean()),
                    "teacher_unabsorbed_per_H": row["boundary_per_H"]
                    + row["pending_per_H"],
                    "predicted_unabsorbed_per_H": audit["predicted_unabsorbed"] / atoms,
                    "teacher_relative_photon_residual": row["relative_photon_residual"],
                    "input_ic_sha256": row["identity"]["ic_sha256"],
                    "native_sha256": row["identity"]["archive_sha256"],
                }
            )
            if split == "blind":
                archive(
                    work / "blind_fields" / f"seed{seed}_{slope}_{variant}.npz",
                    xHI=field,
                    model_sha256=_checksum(model),
                    variant=variant,
                    native_sha256=row["identity"]["archive_sha256"],
                    audit=json.dumps(audit),
                )
    return rows


def _focus_forecasts(
    work: Path, angular: Path, focus: dict, model: dict, variants: tuple, threads: int
) -> dict:
    fields, native, _ = load_case_fields(work, angular, FOCUS_CASE)
    s, c = native["s"], native["c"]
    prior, reserve = _cached_frozen(
        work / "frozen_cache" / "seed107097_rising.npz", s, c, threads
    )
    forecasts = {}
    for variant in variants:
        forecast, audit = emulator.predict(model, variant, s, c, prior, reserve)
        regions = {}
        for name in ("island", "shell"):
            coords = [row["ijk"] for row in focus[name]["cells"]]
            indices = tuple(np.asarray(coords, dtype=np.intp).reshape(-1, 3).T)
            sampled = forecast[indices]
            regions[name] = {
                "cells": [
                    {"ijk": ijk, "predicted_xHI": float(value)}
                    for ijk, value in zip(coords, sampled, strict=True)
                ],
                "predicted_mean": float(sampled.mean()) if sampled.size else None,
                "mae_to_384": region_stats(fields[384][indices], sampled)[
                    "mean_abs_delta"
                ],
                "mae_to_1536": region_stats(fields[1536][indices], sampled)[
                    "mean_abs_delta"
                ],
            }
        forecasts[variant] = {"audit": audit, **regions}
    result = {
        "seed": 107097,
        "slope": "rising",
        "cohort": "historical regression",
        "angular_comparison": "convergence.json",
        "forecasts": forecasts,
    }
    write(work / "focus_emulator.json", result)
    return result


def _aggregate(rows: list) -> dict:
    scores = [r["score"] for r in rows]
    if not scores:
        raise ValueError("Missing validation or blind scores")
    paired = {}
    for row in rows:
        paired.setdefault(row["seed"], {})[row["slope"]] = row["score"]
    slopes = []
    for seed, pair in paired.items():
        falling, rising = (pair[s] for s in SLOPES)
        predicted = 100 * (
            rising["predicted_xhi_volume"] - falling["predicted_xhi_volume"]
        )
        truth = 100 * (rising["teacher_xhi_volume"] - falling["teacher_xhi_volume"])
        sign_ok = abs(truth) < SLOPE_TOLERANCE_PP or np.sign(predicted) == np.sign(
            truth
        )
        slopes.append(
            {
                "seed": seed,
                "predicted_pp": predicted,
                "teacher_pp": truth,
                "delta_pp": predicted - truth,
                "pass": bool(abs(predicted - truth) <= SLOPE_TOLERANCE_PP and sign_ok),
            }
        )
    passed = sum(
        s["mask"]["pass_95pct"]
        and s["power"]["both_primary_power_pass_5pct"] is not False
        and (s["predicted_xhi_volume"] == 0) == (s["teacher_xhi_volume"] == 0)
        and r["audit"]["relative_photon_residual"] <= 1e-9
        for r, s in zip(rows, scores, strict=True)
    )
    islands = [s["islands"] for s in scores]
    counts = {
        key: sum(i[key] for i in islands)
        for key in (
            "teacher_islands",
            "predicted_islands",
            "matched_iou_gt_half",
            "false_islands",
            "stable_teacher_islands",
            "stable_teacher_islands_recovered",
        )
    }
    total_islands = counts["teacher_islands"] + counts["predicted_islands"]
    stable = counts["stable_teacher_islands"]
    return {
        "fields": len(scores),
        "passing_fields": passed,
        "power_applicable_fields": sum(
            s["power"]["both_primary_power_pass_5pct"] is not None for s in scores
        ),
        "passing_slope_pairs": sum(s["pass"] for s in slopes),
        "all_numeric_targets_met": passed == len(scores)
        and all(s["pass"] for s in slopes),
        "mean_field_mae": float(np.mean([s["mae"] for s in scores])),
        "max_relative_photon_residual": max(
            r["audit"]["relative_photon_residual"] for r in rows
        ),
        "object_f1": 2 * counts["matched_iou_gt_half"] / total_islands
        if total_islands
        else None,
        "stable_island_recall": counts["stable_teacher_islands_recovered"] / stable
        if stable
        else None,
        "island_counts": counts,
        "paired_volume_response_pp": slopes,
    }


def select_variant(scores: dict) -> str:
    """Choose from validation results, retaining the earlier control on an exact tie.

    Parameters
    ----------
    scores : dict
        Per-variant aggregates from the prospective validation seeds.

    Returns
    -------
    str
        The validation-selected variant in the prespecified control and correction comparison.
    """

    def rank(name: str) -> tuple:
        row = scores[name]
        return (
            row["passing_fields"],
            row["passing_slope_pairs"],
            row["object_f1"] if row["object_f1"] is not None else -1,
            row["stable_island_recall"]
            if row["stable_island_recall"] is not None
            else -1,
            -row["mean_field_mae"],
        )

    return max(emulator.VARIANTS, key=rank)


def run_study_report(work: Path, angular: Path) -> None:
    """Run the predeclared late-coeval experiment after the transport jobs finish.

    Parameters
    ----------
    work, angular : Path
        New study directory and completed historical 96/384-direction archive.
    """
    convergence = write_convergence(work, angular, [FOCUS_CASE])
    if not convergence["complete"]:
        raise ValueError("Unfinished focus transport")
    split_check = audit_prospective_splits(work, STUDY_CASES)
    # The original split auditor also describes other, older experiments.
    split_check.pop("metrics", None)
    threads = int(os.environ.get("PBS_NCPUS", "1"))
    model = emulator.fit(samples for _, samples, _ in _samples(work, "train", threads))
    if model["training_seeds"] != sorted(SPLITS["train"]):
        raise ValueError("Model was not fit on the prespecified training realizations")

    validation = _evaluate(work, "validation", model, emulator.VARIANTS, threads)
    val_scores = {
        v: _aggregate([r for r in validation if r["variant"] == v])
        for v in emulator.VARIANTS
    }
    selected = select_variant(val_scores)
    write(
        work / "validation.json",
        {"angular_pair": [96, 384], "aggregate": val_scores, "rows": validation},
    )
    bundle = {
        "commit": work.name,
        "selected_variant": selected,
        "model": model,
        "validation_seeds": list(SPLITS["validation"]),
        "selection_order": [
            "passing_fields",
            "passing_slope_pairs",
            "object_f1",
            "stable_island_recall",
            "lowest_mean_field_mae",
        ],
    }
    write(work / "study_model.json", bundle)
    bundle_sha256 = hashlib.sha256((work / "study_model.json").read_bytes()).hexdigest()

    variants = tuple(dict.fromkeys(("frozen", selected)))
    blind = _evaluate(work, "blind", model, variants, threads)
    blind_scores = {
        v: _aggregate([r for r in blind if r["variant"] == v]) for v in variants
    }
    write(
        work / "blind.json",
        {
            "angular_pair": [384, 1536],
            "model_sha256": _checksum(model),
            "study_bundle_sha256": bundle_sha256,
            "aggregate": blind_scores,
            "rows": blind,
        },
    )
    best, base = blind_scores[selected], blind_scores["frozen"]
    recovered = (
        best["island_counts"]["stable_teacher_islands_recovered"]
        - base["island_counts"]["stable_teacher_islands_recovered"]
    )
    false = (
        best["island_counts"]["false_islands"] - base["island_counts"]["false_islands"]
    )
    unmatched = (
        best["island_counts"]["predicted_islands"]
        - best["island_counts"]["matched_iou_gt_half"]
        - base["island_counts"]["predicted_islands"]
        + base["island_counts"]["matched_iou_gt_half"]
    )
    _focus_forecasts(work, angular, convergence["focus"], model, variants, threads)
    summary = {
        "complete": True,
        "work_directory": str(work),
        "redshift": 6.5,
        "periods": 8,
        "selected_variant": selected,
        "model_sha256": _checksum(model),
        "study_bundle_sha256": bundle_sha256,
        "split_seeds": {k: list(SPLITS[k]) for k in ("train", "validation", "blind")},
        "split_audit": split_check,
        "convergence_file": "convergence.json",
        "focus_emulator_file": "focus_emulator.json",
        "validation": val_scores,
        "blind": blind_scores,
        "blind_numeric_targets_met": best["all_numeric_targets_met"],
        "blind_has_stable_islands": best["island_counts"]["stable_teacher_islands"] > 0,
        "blind_additional_stable_islands_recovered": recovered,
        "blind_additional_false_islands": false,
        "blind_additional_unmatched_predictions_iou50": unmatched,
        "blind_improved_recovery_without_more_false_islands": (
            selected != "frozen" and recovered > 0 and false <= 0
        ),
    }
    from .island_study_text import write_results

    write_results(work, summary, convergence, blind)
    write(work / "summary.json", summary)
    sys.stdout.write(
        json.dumps(
            {
                k: summary[k]
                for k in (
                    "selected_variant",
                    "blind_numeric_targets_met",
                    "blind_additional_stable_islands_recovered",
                    "blind_additional_false_islands",
                )
            },
            indent=2,
        )
        + "\n"
    )
