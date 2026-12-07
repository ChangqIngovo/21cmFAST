"""Compare both redshift training arms on all paired evaluation snapshots."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from statistics import fmean
from tempfile import TemporaryDirectory

from research.pc_analytic_emulator.late_campaign.island_runtime.correction_power import five_percent
from research.pc_transfer_emulator.gadi_campaign import report as validation
from research.pc_transfer_emulator.gadi_campaign.protocol import CONTROL_SEEDS, redshifts, seeds

ARMS = ("late", "full")


def fit_identity(fits, evaluation_seeds):
    manifest = validation._read(fits / "training.json")
    train_seed = manifest["design"]["train_seed"]
    budget = manifest["design"]["interaction_budget"]
    if train_seed in evaluation_seeds:
        raise ValueError(f"Training seed {train_seed} is in the evaluation cohort")
    digests = {}
    for arm in ARMS:
        path = fits / arm / "model.json"
        with path.open("rb") as stream:
            digests[arm] = hashlib.file_digest(stream, "sha256").hexdigest()
        recorded = manifest["arms"][arm]
        model = validation._read(path)
        if (digests[arm] != recorded["model_sha256"] or model["train_seed"] != train_seed
                or model["samples"] != budget or recorded["interactions"] != budget):
            raise ValueError(f"Training manifest does not match {path}")
    return digests, train_seed, budget


def read_seed(evaluation, seed, epochs, digests):
    folder = evaluation / f"seed{seed}"
    receipt = validation._read(folder / "complete.json")
    implementation = receipt.get("implementation_sha256")
    if (receipt.get("seed") != seed or receipt.get("redshifts") != list(epochs)
            or receipt.get("model_sha256") != digests or not validation._sha(implementation)):
        raise ValueError(f"Invalid completion receipt for seed {seed}")
    filenames = {f"z{z:g}.json" for z in epochs}
    if {p.name for p in folder.glob("z*.json")} != filenames:
        raise ValueError(f"Incomplete or unexpected snapshot files for seed {seed}")
    rows = []
    for z in epochs:
        path = folder / f"z{z:g}.json"
        pair = validation._read(path)
        native = pair.get("native_sha256")
        if (pair.get("seed") != seed or pair.get("z") != z or not validation._sha(native)
                or set(pair["arms"]) != set(ARMS) or pair.get("implementation_sha256") != implementation):
            raise ValueError(f"Incompatible pair metadata in {path}")
        row = {"seed": seed, "z": z}
        for arm in ARMS:
            source = pair["arms"][arm]
            row[arm] = validation._score_row(source, seed, z, model_sha256=digests[arm])
            if source["input_sha256"]["native"] != native:
                raise ValueError(f"Native input differs in {path} ({arm})")
            raw, normalized = five_percent(source)
            both = None if raw is None else bool(raw and normalized and source["low_k_spectral_status"] == "defined")
            if source.get("both_power_pass") is not both:
                raise ValueError(f"Invalid power verdict in {path} ({arm})")
            row[arm].update(raw_power_pass=raw, normalized_power_pass=normalized, both_power_pass=both)
        for key in ("teacher_mass", "core_teacher", "native_MAE", "teacher_transport_audit"):
            if pair["arms"]["late"].get(key) != pair["arms"]["full"].get(key):
                raise ValueError(f"Teacher or native field differs between arms in {path} ({key})")
        rows.append(row)
    return implementation, rows


def statistics(pairs):
    result = {"snapshot_pairs": len(pairs)}
    for arm in ARMS:
        rows = [pair[arm] for pair in pairs]
        signal = [r for r in rows if r["teacher_mass"] > 0]
        cores = [r for r in rows if r["core_teacher"]]
        tp, fp, fn = (sum(r[key] for r in rows) for key in ("core_tp", "core_fp", "core_fn"))
        stats = {
            "mean_MAE": fmean(r["MAE"] for r in rows), "max_MAE": max(r["MAE"] for r in rows),
            "strict_pass_epochs": sum(r["status"] == "passed" for r in rows),
            "core_tp": tp, "core_fp": fp, "core_fn": fn,
            "pooled_core_precision": tp / (tp + fp) if tp + fp else None,
            "pooled_core_recall": tp / (tp + fn) if tp + fn else None,
            "teacher_core_epochs": len(cores),
            "precision_recall_pass_95": sum(100 * r["core_tp"] >= 95 * max(r["core_teacher"], r["core_predicted"])
                                            for r in cores),
            "empty_teacher_core_with_false_cells": sum(r["core_teacher"] == 0 and r["core_fp"] > 0 for r in rows),
            "signal_epochs": len(signal),
            "raw_power_pass_5pct": sum(r["raw_power_pass"] for r in signal),
            "normalized_power_pass_5pct": sum(r["normalized_power_pass"] for r in signal),
            "both_power_pass_5pct": sum(r["both_power_pass"] for r in signal),
            "missed_saturations": sum(r["teacher_mass"] == 0 and r["predicted_mass"] > 0 for r in rows),
            "false_saturations": sum(r["teacher_mass"] > 0 and r["predicted_mass"] == 0 for r in rows),
        }
        for key in (*validation.RESIDUALS, *validation.POWER):
            stats["max_abs_" + key] = max((abs(r[key]) for r in rows if r[key] is not None), default=None)
        result.update({arm + "_" + key: value for key, value in stats.items()})
    deltas = [r["full"]["MAE"] - r["late"]["MAE"] for r in pairs]
    result.update(mean_MAE_full_minus_late=fmean(deltas), lower_MAE_with_full=sum(d < 0 for d in deltas),
                  equal_MAE=sum(d == 0 for d in deltas), higher_MAE_with_full=sum(d > 0 for d in deltas),
                  strict_pass_only_full=sum(r["full"]["status"] == "passed" and r["late"]["status"] == "failed"
                                            for r in pairs),
                  strict_pass_only_late=sum(r["late"]["status"] == "passed" and r["full"]["status"] == "failed"
                                            for r in pairs))
    return result


def report(evaluation, fits, output):
    cohort, epochs = seeds(), redshifts()
    digests, train_seed, budget = fit_identity(fits, cohort)
    pairs, implementations = [], set()
    for seed in cohort:
        identity, subset = read_seed(evaluation, seed, epochs, digests)
        implementations.add(identity)
        pairs.extend(subset)
    if len(implementations) != 1:
        raise ValueError("Evaluation seeds were scored using different implementations")
    summary = {
        "complete": True, "evaluation_seeds": list(cohort), "redshifts": list(epochs),
        "train_seed": train_seed, "interactions_per_arm": budget, "model_sha256": digests,
        "implementation_sha256": implementations.pop(), "statistics": statistics(pairs),
    }
    independent = [r for r in pairs if r["seed"] not in CONTROL_SEEDS]
    if independent:
        summary["independent_seeds_statistics"] = statistics(independent)
    per_epoch = []
    for pair in pairs:
        row = {"seed": pair["seed"], "z": pair["z"], "teacher_mass": pair["late"]["teacher_mass"],
               "core_teacher": pair["late"]["core_teacher"], "MAE_full_minus_late": pair["full"]["MAE"] - pair["late"]["MAE"]}
        for arm in ARMS:
            row.update({arm + "_" + key: value for key, value in pair[arm].items()
                        if key not in ("teacher_mass", "core_teacher")})
        per_epoch.append(row)
    output.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output) as stage:
        tmp = Path(stage)
        validation._csv(tmp / "per_epoch.csv", per_epoch[0].keys(), per_epoch)
        for name, values, key in (("per_redshift.csv", epochs, "z"), ("per_seed.csv", cohort, "seed")):
            grouped = [{key: v, **statistics([r for r in pairs if r[key] == v])} for v in values]
            validation._csv(tmp / name, grouped[0].keys(), grouped)
        (tmp / "summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
        for name in ("per_epoch.csv", "per_redshift.csv", "per_seed.csv", "summary.json"):
            os.replace(tmp / name, output / name)
    return summary


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("evaluation", "fits", "output"):
        cli.add_argument("--" + name, type=Path, required=True)
    args = cli.parse_args()
    summary = report(args.evaluation, args.fits, args.output)["statistics"]
    print(f"{summary['snapshot_pairs']} paired snapshots; mean MAE (full minus late) = "
          f"{summary['mean_MAE_full_minus_late']:.6g}; reports in {args.output}")


if __name__ == "__main__":
    main()
