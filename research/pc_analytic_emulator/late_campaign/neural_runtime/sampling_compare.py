"""Compare nested training-set sizes using paired, fixed-seed development histories."""
import argparse
import csv
import hashlib
import json
import math
from pathlib import Path
import sys
from statistics import mean
from tempfile import TemporaryDirectory

if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from research.pc_analytic_emulator.late_campaign.neural_runtime.sampling_design import (
    BASE_SEEDS, DEV_SEED, IN_SAMPLE_Z, SIZES, training_seeds,
)
TRAIN_Z = {i / 2 for i in range(6, 41)} | {i / 10 for i in range(60, 71)} | {6.15, 6.25, 6.35}
DEV_Z = TRAIN_Z | {6.275, 6.325}
PROTOCOL = ("parent_protocol_sha256", "physics_identity", "training_code_sha256",
            "source_code_sha256", "fit_options", "baseline_model_sha256")
ARTIFACTS = {"model.json", "inputs.json", "summary.json", "rows.csv", "shells.csv", "training_late.csv"}
REPORTS = ("summary.json", "learning_curve.csv", "late_epochs.csv")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_json(path):
    return json.loads(path.read_text())


def read_rows(path, role, seeds, epochs):
    with path.open(newline="") as stream:
        rows = [r for r in csv.DictReader(stream) if r["method"] == "native_neural"]
    keys = {(int(r["seed"]), float(r["z"])) for r in rows}
    expected = {(s, z) for s in seeds for z in epochs}
    if (keys != expected or len(rows) != len(expected)
            or any(r["role"] != role or r["input_kind"] != "coeval" or int(r["dimension"]) != 128
                   for r in rows)):
        raise ValueError(f"Incomplete, duplicate or unexpected {role} epochs in {path}")
    return sorted(rows, key=lambda r: (int(r["seed"]), -float(r["z"])))


def inventory(rows):
    """Teacher-side quantities must also agree in the measured CSVs."""
    return [(r["seed"], float(r["z"]), float(r["teacher_mass"]), int(r["core_teacher"]),
             int(r["teacher_components"]), float(r["native_MAE"])) for r in rows]


def fit_inputs(folder, size):
    receipt = read_json(folder / "outputs.json")["outputs"]
    if set(receipt) != ARTIFACTS or any(digest(folder / name) != sha for name, sha in receipt.items()):
        raise ValueError(f"Inconsistent fit receipt in {folder}")
    config = read_json(folder / "inputs.json")
    report = read_json(folder / "summary.json")
    if (config["train_seeds"] != list(training_seeds(size)) or config["development_seed"] != DEV_SEED
            or config["train_redshifts"] != sorted(TRAIN_Z, reverse=True)
            or config["evaluation_redshifts"] != sorted(DEV_Z, reverse=True)
            or config["in_sample_seeds"] != list(BASE_SEEDS) or config["in_sample_redshifts"] != list(IN_SAMPLE_Z)
            or set(config["records"]) != {str(s) for s in (*training_seeds(size), DEV_SEED)}
            or config["fit_options"] != {} or not report["complete"] or report["model"] != "native_neural"
            or report["evaluation_roles"] != {str(DEV_SEED): "development"}
            or report["low_k_power_tolerance"] != 0.05 or report["neutral_cell_threshold"] != 0.9):
        raise ValueError(f"Unexpected split or model protocol in {folder}")
    if size == 3 and receipt["model.json"] != config["baseline_model_sha256"]:
        raise ValueError("The 3-seed model is not the published baseline")
    return config


def number(row, key):
    value = row[key]
    if value in (None, ""):
        return None
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"Non-finite {key} for seed {row['seed']} at z={row['z']}")
    return value


def boolean(row, key):
    return {"True": True, "False": False}[row[key]]


def epoch(row):
    teacher_mass, predicted_mass = (number(row, k) for k in ("teacher_mass", "predicted_mass"))
    tp, fp, fn, n = (int(row[k]) for k in ("core_tp", "core_fp", "core_fn", "core_teacher"))
    if tp + fn != n or tp + fp != int(row["core_predicted"]):
        raise ValueError(f"Inconsistent high-neutral counts at {row['seed']}, {row['z']}")
    raw = number(row, "worst_low_k_fractional_error")
    norm = number(row, "worst_normalized_low_k_fractional_error")
    complete_power = (teacher_mass > 0 and row["low_k_spectral_status"] == "defined"
                      and int(row["low_k_defined"]) == int(row["normalized_low_k_defined"]) == 8
                      and raw is not None and norm is not None)
    return dict(seed=int(row["seed"]), z=float(row["z"]), teacher_mass=teacher_mass,
                predicted_mass=predicted_mass, abs_mass_error=abs(predicted_mass-teacher_mass),
                neutral_mass_ratio=predicted_mass/teacher_mass if teacher_mass > 0 else None,
                field_MAE=number(row, "MAE"), core_teacher=n, core_tp=tp, core_fp=fp, core_fn=fn,
                precision=tp/(tp+fp) if tp+fp else None, recall=tp/n if n else None,
                core_iou=tp/(tp+fp+fn) if tp+fp+fn else None,
                nonempty_core_pass_95=(tp >= .95*n and tp >= .95*(tp+fp)) if n else None,
                raw_worst_low_k=raw, normalized_worst_low_k=norm,
                nonzero_complete_power=complete_power if teacher_mass > 0 else None,
                nonzero_shells_pass_5pct=(complete_power and max(raw, norm) <= .05)
                if teacher_mass > 0 else None,
                missed_saturation=boolean(row,"missed_saturation"),
                false_saturation=boolean(row,"false_saturation"), ledger_passed=boolean(row,"ledger_passed"),
                relative_ledger=number(row,"relative_ledger"), original_passed=boolean(row,"passed"))


def summarize(size, split, rows):
    positive = [r for r in rows if r["core_teacher"]]
    signal = [r for r in rows if r["teacher_mass"] > 0]
    return dict(train_seeds=size, split=split, epochs=len(rows),
                mean_field_MAE=mean(r["field_MAE"] for r in rows),
                mean_abs_mass_error=mean(r["abs_mass_error"] for r in rows),
                max_abs_mass_error=max(r["abs_mass_error"] for r in rows),
                nonempty_core_epochs=len(positive),
                recall_pass_95=sum(r["recall"] >= .95 for r in positive),
                precision_recall_pass_95=sum(r["nonempty_core_pass_95"] for r in positive),
                min_recall=min((r["recall"] for r in positive), default=None),
                min_defined_precision=min((r["precision"] for r in positive if r["precision"] is not None),
                                          default=None),
                empty_teacher_core_with_false_cells=sum(r["core_teacher"]==0 and r["core_fp"]>0 for r in rows),
                nonzero_teacher_epochs=len(signal),
                incomplete_power_epochs=sum(not r["nonzero_complete_power"] for r in signal),
                both_power_pass_5pct=sum(r["nonzero_shells_pass_5pct"] for r in signal),
                missed_saturations=sum(r["missed_saturation"] for r in rows),
                false_saturations=sum(r["false_saturation"] for r in rows),
                max_relative_ledger=max(r["relative_ledger"] for r in rows),
                original_contract_passed_epochs=sum(r["original_passed"] for r in rows))


def write_csv(path, rows):
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def compare(root):
    curves, late, receipts = [], [], {}
    reference, baseline_config, previous_records = None, None, {}
    for size in SIZES:
        folder = root / "fits" / f"n{size}"
        config = fit_inputs(folder, size)
        dev = read_rows(folder / "rows.csv", "development", [DEV_SEED], DEV_Z)
        train = read_rows(folder / "training_late.csv", "in_sample", BASE_SEEDS, IN_SAMPLE_Z)
        paired = (inventory(dev), inventory(train))
        if reference is not None and (paired != reference or
                any(config[k] != baseline_config[k] for k in PROTOCOL) or
                any(config["records"].get(seed) != sha for seed, sha in previous_records.items())):
            raise ValueError(f"Teacher, native inputs or training recipe changed at n={size}")
        if reference is None:
            reference, baseline_config = paired, config
        previous_records = config["records"]
        receipts[str(size)] = digest(folder / "outputs.json")
        dev, train = list(map(epoch, dev)), list(map(epoch, train))
        late_dev = [r for r in dev if 6.1 <= r["z"] <= 6.9]
        curves.extend((summarize(size, "development_full", dev),
                       summarize(size, "development_late", late_dev),
                       summarize(size, "in_sample_fixed_late", train)))
        late.extend(dict(train_seeds=size, split="development", **r) for r in dev if 5.5 <= r["z"] <= 7)
        late.extend(dict(train_seeds=size, split="in_sample", **r) for r in train)
    changes = []
    for old, new in ((3,6), (6,12), (3,12)):
        for split in ("development_full", "development_late", "in_sample_fixed_late"):
            before, after = [next(r for r in curves if r["train_seeds"]==size and r["split"]==split)
                             for size in (old, new)]
            delta = {k: after[k]-before[k] for k in ("mean_abs_mass_error", "mean_field_MAE",
                     "precision_recall_pass_95","both_power_pass_5pct","missed_saturations",
                     "false_saturations","original_contract_passed_epochs")}
            changes.append(dict(from_training_seeds=old, to_training_seeds=new, split=split,
                                change_after_minus_before=delta))
    summary = dict(complete=True, development_seed=DEV_SEED, training_seed_order=training_seeds(max(SIZES)), fit_receipt_sha256=receipts,
                   development_late_redshift_range=[6.1,6.9], training_check_redshifts=sorted(IN_SAMPLE_Z),
                   high_neutral_cell_threshold=0.9, min_precision_and_recall=0.95,
                   raw_and_normalized_low_k_tolerance=0.05, metrics=curves, paired_changes=changes,
                   development_at_z6_25=[r for r in late if r["split"]=="development" and r["z"]==6.25])
    with TemporaryDirectory(dir=root, prefix=".learning_curve_") as temp:
        staged = Path(temp) / "reports"
        staged.mkdir()
        write_csv(staged/"learning_curve.csv", curves)
        write_csv(staged/"late_epochs.csv", late)
        (staged/"summary.json").write_text(json.dumps(summary, indent=2, allow_nan=False)+"\n")
        final = root / "reports"
        if final.exists():
            if not all((final/name).is_file() and digest(final/name)==digest(staged/name) for name in REPORTS):
                raise ValueError(f"Existing comparison differs from these paired fits: {final}")
        else:
            staged.rename(final)
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", required=True, type=Path)
    args = cli.parse_args()
    result = compare(args.root)
    for stats in result["metrics"]:
        if stats["split"] == "development_late":
            print("n={train_seeds}: late mean |mass error|={mean_abs_mass_error:.5g}; "
                  "precision+recall >=95%: {precision_recall_pass_95}/{nonempty_core_epochs}; "
                  "both power errors <=5%: {both_power_pass_5pct}/{nonzero_teacher_epochs}".format(**stats))
