"""Summarize frozen validation rows, including partial and unsuccessful seeds."""
import csv
import fcntl
import json
import math
import os
import re
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

from .protocol import CONTROL_SEEDS, METHOD, MODEL_SHA256, redshifts, seeds


COUNTS = ("core_teacher", "core_predicted", "core_tp", "core_fp", "core_fn")
RESIDUALS = ("relative_ledger", "model_preprojection_signed_ledger", "teacher_relative_ledger")
POWER = ("worst_low_k_fractional_error", "worst_normalized_low_k_fractional_error")
NUMERIC = ("MAE", "teacher_mass", "predicted_mass", "signed_mass_error", *RESIDUALS)
METRICS = (*NUMERIC, "native_MAE", *COUNTS, "core_precision", "core_recall", *POWER,
           "low_k_defined", "normalized_low_k_defined", "low_k_undefined",
           "teacher_components", "predicted_components", "missed_saturation", "false_saturation",
           "model_forward_seconds", "teacher_forward_seconds")
EPOCH_COLUMNS = ("seed", "seed_type", "z", "phase", "status", *METRICS, "reason")


def _read(path):
    with path.open() as stream:
        value = json.load(stream)
    if not isinstance(value, dict):
        raise ValueError(f"{path.name} is not a JSON object")
    return value


def _sha(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _finite(value):
    return type(value) in (float, int) and math.isfinite(value)


def _configuration(config, seed, epochs):
    expected = {"seed": seed, "method": METHOD, "model_sha256": MODEL_SHA256,
                "box": 256, "reference": "packed"}
    if any(config.get(k) != v for k, v in expected.items()):
        raise ValueError("configuration seed, method, weights, box or teacher mismatch")
    zs = config.get("epochs")
    if not isinstance(zs, list) or len(zs) != len(epochs) or set(zs) != set(epochs):
        raise ValueError("configuration epoch set differs from protocol")
    if not _sha(config.get("implementation_sha256")):
        raise ValueError("missing implementation digest")


def _score_row(row, seed, z, *, model_sha256=MODEL_SHA256):
    if (row.get("seed"), row.get("z"), row.get("model"), row.get("configuration")) != (
            seed, z, METHOD, model_sha256):
        raise ValueError("row seed, redshift, model or weights mismatch")
    inputs = row.get("input_sha256")
    if not isinstance(inputs, dict) or not _sha(inputs.get("native")) or inputs.get("reference", 1) is not None:
        raise ValueError("row lacks native digest or uses a different teacher source")
    audit = row.get("teacher_transport_audit")
    geometry = {"directions": 96, "exposure_steps": 32, "grid_side": 128,
                "box_len_cMpc": 256, "redshift": z}
    if (not isinstance(audit, dict) or audit.get("complete") is not True or
            any(audit.get(k) != v for k, v in geometry.items()) or
            audit.get("relative_photon_residual") != row.get("teacher_relative_ledger")):
        raise ValueError("missing or mismatched finite teacher geometry, seed epoch or ledger")
    for key in NUMERIC:
        if not _finite(row.get(key)):
            raise ValueError(f"missing or nonfinite {key}")
    if not all(type(row.get(k)) is int and row[k] >= 0 for k in COUNTS):
        raise ValueError("invalid mask counts")
    teacher, predicted, tp, fp, fn = (row[k] for k in COUNTS)
    if teacher != tp + fn or predicted != tp + fp:
        raise ValueError("mask counts disagree")
    for key, denominator in (("core_precision", predicted), ("core_recall", teacher)):
        observed = row.get(key)
        if denominator and (not _finite(observed) or not math.isclose(observed, tp / denominator)):
            raise ValueError(f"inconsistent {key}")
        if not denominator and observed is not None:
            raise ValueError(f"{key} must be undefined for an empty denominator")
    for key in POWER:
        if key not in row or (row[key] is not None and (not _finite(row[key]) or row[key] < 0)):
            raise ValueError(f"invalid {key}")
    passed = row.get("strict_pass")
    failures = row.get("strict_failures")
    if type(passed) is not bool or not isinstance(failures, list) or passed == bool(failures):
        raise ValueError("inconsistent strict verdict")
    if any(not isinstance(k, str) for k in failures):
        raise ValueError("invalid failed checks")
    if row["MAE"] < 0 or not all(0 <= row[k] <= 1 for k in ("teacher_mass", "predicted_mass")):
        raise ValueError("nonphysical neutral fraction or MAE")
    if row["relative_ledger"] < 0 or row["teacher_relative_ledger"] < 0:
        raise ValueError("negative absolute ledger residual")
    has_signal = row["teacher_mass"] > 0
    spectral_ok = (row.get("low_k_defined") == 8 and row.get("normalized_low_k_defined") == 8
                   and row.get("low_k_undefined") == 0
                   and all(row[k] is not None and row[k] <= .05 for k in POWER))
    if passed and (any(abs(row[k]) > 1e-10 for k in RESIDUALS) or
                   100 * tp < 95 * max(teacher, predicted) or
                   (has_signal and not spectral_ok) or ((not has_signal) != (row["predicted_mass"] == 0))):
        raise ValueError("reported pass disagrees with morphology, power or ledger")
    return {"status": "passed" if passed else "failed",
            "phase": "late" if row["teacher_mass"] <= .05 else "active_or_early",
            **{k: row.get(k) for k in METRICS}, "reason": "|".join(failures)}


def _statistics(rows):
    valid = [r for r in rows if r["status"] in ("passed", "failed")]
    n = Counter(r["status"] for r in rows)
    result = {"expected": len(rows), "paired": len(valid), "passed": n["passed"],
              "failed": n["failed"], "missing": n["missing"], "invalid": n["invalid"],
              "FP": sum(r["core_fp"] for r in valid), "FN": sum(r["core_fn"] for r in valid)}
    for key in ("MAE", "signed_mass_error", *RESIDUALS, *POWER):
        result["max_abs_" + key] = max((abs(r[key]) for r in valid if r[key] is not None), default=None)
    timed = [r for r in valid if all(_finite(r[k]) and r[k] > 0 for k in
                                    ("model_forward_seconds", "teacher_forward_seconds"))]
    result["timed_pairs"] = len(timed)
    result["teacher_to_model_forward_time_ratio"] = (
        sum(r["teacher_forward_seconds"] for r in timed) /
        sum(r["model_forward_seconds"] for r in timed) if timed else None)
    for key in ("core_precision", "core_recall"):
        result["min_" + key] = min((r[key] for r in valid if r["core_teacher"] and r[key] is not None),
                                   default=None)
    return result


def read_seed(root: Path, commit: str, seed: int):
    """Return a seed record and exactly one output row per prescribed redshift."""
    folder = root / "reports" / METHOD / commit / f"seed{seed}"
    epochs = redshifts()
    kind = "control" if seed in CONTROL_SEEDS else "independent"
    expected = {f"z{z:g}.json" for z in epochs}
    names = {p.name for p in (folder / "rows").glob("*.json")}
    config_file = folder / "configuration.json"
    final = folder / "summary.json"
    errors = []
    config_error = ""
    if config_file.exists() or names or final.exists():
        try:
            _configuration(_read(config_file), seed, epochs)
        except (OSError, ValueError, TypeError) as exc:
            config_error = f"invalid configuration ({exc})"
            errors.append(config_error)
    if names - expected:
        errors.append("unexpected row files: " + ", ".join(sorted(names - expected)))
    rows = []
    for z in epochs:
        name = f"z{z:g}.json"
        row = {"seed": seed, "seed_type": kind, "z": z, "status": "missing", "reason": ""}
        if name in names:
            try:
                if config_error:
                    raise ValueError(config_error)
                row.update(_score_row(_read(folder / "rows" / name), seed, z))
            except (OSError, ValueError, TypeError) as exc:
                row.update(status="invalid", reason=str(exc))
        rows.append(row)
    stats = _statistics(rows)
    complete = False
    if final.exists():
        try:
            summary = _read(final)
            if (summary.get("epochs") != len(epochs) or summary.get("passed_epochs") != stats["passed"]
                    or summary.get("all_epochs_passed") is not (stats["passed"] == len(epochs))
                    or stats["paired"] != len(epochs)):
                raise ValueError("summary contradicts the scored rows")
            complete = not errors
        except (OSError, ValueError, TypeError) as exc:
            errors.append(f"invalid final summary ({exc})")
    if errors or stats["invalid"]:
        status = "invalid"
    elif complete:
        status = "failed" if stats["failed"] else "passed"
    elif stats["paired"] == len(epochs):
        status = "awaiting_summary"
    elif stats["paired"] or config_file.exists():
        status = "partial"
    else:
        status = "missing"
    return {"seed": seed, "seed_type": kind, "status": status, "complete": complete,
            **stats, "reason": " | ".join(errors)}, rows


def seed_finished(root: Path, commit: str, seed: int) -> bool:
    """Both completed passing seeds and completed scientific failures are reusable."""
    seed_info, _ = read_seed(root, commit, seed)
    return seed_info["complete"]


def _csv(path, columns, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


def report(root: Path, commit: str) -> int:
    """Publish tables and return 0 for pass, 1 for failed/invalid, or 2 for pending."""
    out = root / "campaigns" / commit
    out.mkdir(parents=True, exist_ok=True)
    with (out / "report.lock").open("a") as lock, TemporaryDirectory(dir=out) as stage:
        fcntl.flock(lock, fcntl.LOCK_EX)
        pairs = [read_seed(root, commit, seed) for seed in seeds()]
        summaries = [info for info, _ in pairs]
        all_rows = [r for _, rows in pairs for r in rows]
        stats = _statistics(all_rows)
        states = Counter(s["status"] for s in summaries)
        complete = all(s["complete"] for s in summaries)
        invalid = bool(states["invalid"])
        failed = bool(stats["failed"])
        status = "invalid" if invalid else "failed" if failed else "passed" if complete else "incomplete"
        summary = {"commit": commit, "method": METHOD, "model_sha256": MODEL_SHA256,
                   "status": status, "complete": complete, "all_epochs_passed": status == "passed",
                   "seed_states": dict(states), "seed_count": len(summaries),
                   "epochs_per_seed": len(redshifts()), "metrics": stats,
                   "seed_groups": {
                       k: {"seeds": sum(s["seed_type"] == k for s in summaries),
                           "completed_seeds": sum(s["seed_type"] == k and s["complete"] for s in summaries),
                           "passed_seeds": sum(s["seed_type"] == k and s["status"] == "passed" for s in summaries),
                           **_statistics([r for r in all_rows if r["seed_type"] == k])}
                       for k in ("control", "independent")},
                   "phases": {k: _statistics([r for r in all_rows if r.get("phase") == k])
                              for k in ("active_or_early", "late")}}
        target = next((r for r in all_rows if r["seed"] == 77021 and r["z"] == 6.25), None)
        if target:
            prior_mass = .004001034390770138
            measured_mass = target.get("teacher_mass")
            summary["control_77021_z6_25"] = {
                "status": target["status"], "prior_teacher_high_cells": 5494,
                "observed_teacher_high_cells": target.get("core_teacher"), "prior_teacher_mass": prior_mass,
                "observed_teacher_mass": measured_mass,
                "observed_minus_prior_teacher_mass": measured_mass - prior_mass if measured_mass is not None else None,
                "FP": target.get("core_fp"), "FN": target.get("core_fn")}
        tmp = Path(stage)
        _csv(tmp / "per_seed.csv", summaries[0].keys(), summaries)
        _csv(tmp / "per_epoch.csv", EPOCH_COLUMNS, all_rows)
        (tmp / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        for name in ("per_seed.csv", "per_epoch.csv", "summary.json"):
            os.replace(tmp / name, out / name)
    print(f"{status}: {stats['paired']}/{stats['expected']} paired, "
          f"{stats['failed']} failed, {stats['missing']} missing, {stats['invalid']} invalid rows; "
          f"{states['passed']}/{len(summaries)} seeds passed")
    if target:
        print(f"77021 z=6.25 {target['status']}: teacher={target.get('core_teacher')}, "
              f"(prior 5494), teacher mass={target.get('teacher_mass')} (prior {prior_mass}), "
              f"FP={target.get('core_fp')}, FN={target.get('core_fn')}, MAE={target.get('MAE')}")
    print(out)
    return 1 if invalid or failed else 0 if complete else 2
