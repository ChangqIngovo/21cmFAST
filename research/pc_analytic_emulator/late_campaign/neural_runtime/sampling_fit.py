"""Evaluate nested training-seed counts on a shared, independently prepared development history."""
import argparse
import csv
import os
from pathlib import Path
import sys


if __name__ == "__main__" and not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[4]))

from research.pc_analytic_emulator.late_campaign.neural_runtime import gadi

gadi.prior.experiment.prior.use_checkout()

import numpy as np

from research.pc_analytic_emulator.late_campaign.neural_runtime import experiment, network
from research.pc_analytic_emulator.late_campaign.neural_runtime.sampling_design import (
    BASE_SEEDS, DEV_SEED, IN_SAMPLE_Z, SIZES, training_seeds,
)


CODE_ROOT = Path(__file__).resolve().parents[4]
PRODUCTS = ("model.json", "rows.csv", "shells.csv", "training_late.csv", "summary.json", "inputs.json")
archive = gadi.archive


def sealed_file(root, job, relative):
    """Read one selected product of a completed stage without opening other evaluation fields."""
    path = root / relative
    receipt = root / "jobs" / (job + ".sha256")
    entries = [line.split(maxsplit=1) for line in receipt.read_text().splitlines()]
    if any(len(row) != 2 for row in entries):
        raise ValueError(f"Invalid completion receipt: {receipt}")
    digest = archive.digest(path)
    if [value for value, name in entries if name == relative] != [digest]:
        raise ValueError(f"Missing or changed input: {path} in {receipt}")
    return path, digest


def inputs_for(root, baseline_root, size):
    train_seeds = training_seeds(size)
    train, dev, records = [], [], {}
    for seed in (*train_seeds, DEV_SEED):
        origin = baseline_root if seed in (*BASE_SEEDS, DEV_SEED) else root
        path, checksum = sealed_file(origin, f"prepare_{seed}", f"inputs/seed{seed}/records.json")
        rows = archive.read(path)
        if not rows or any(r["seed"] != seed or not r.get("initial_conditions_sha256")
                           or r.get("input_kind", "coeval") != "coeval" for r in rows):
            raise ValueError(f"Invalid coeval history for seed {seed}")
        (dev if seed == DEV_SEED else train).extend(rows)
        records[str(seed)] = checksum

    eval_z = gadi.EVAL_EPOCHS
    train_z = gadi.TRAIN_EPOCHS
    experiment.correction_eval.check_split(train, dev, {DEV_SEED: eval_z})
    if experiment._coverage(train) != {s: train_z for s in train_seeds}:
        raise ValueError("Incomplete training histories")
    physics = train[0]["physics_identity"]
    protocol = archive.digest(Path(os.environ["PC_LATE_PARENT"]) / "evaluation/protocol.json")
    for row in (*train, *dev):
        gadi.check_transport(row["teacher_transport"])
        if row["physics_identity"] != physics or row["teacher_transport"]["parent_protocol_sha256"] != protocol:
            raise ValueError(f"Physics or reference teacher mismatch at {row['seed']}, z={row['redshift']}")

    model_file, model_hash = sealed_file(baseline_root, "evaluate_0", "reports/model.json")
    outputs_file, _ = sealed_file(baseline_root, "evaluate_0", "reports/outputs.json")
    baseline = archive.read(outputs_file)
    if (baseline["outputs"]["model.json"] != model_hash
            or any(baseline["records"][str(s)] != records[str(s)] for s in (*BASE_SEEDS, DEV_SEED))):
        raise ValueError("Original training or development inputs differ from the published campaign")
    model = archive.read(model_file)
    base = model["training_provenance"]
    code_hashes = experiment.model_source_hashes(training=True)
    if (base["physics_identity"] != physics or base["training_code_sha256"] != code_hashes
            or base["train_seeds"] != list(BASE_SEEDS) or base["fit_options"] != {}
            or base["box_cMpc"] != gadi.BOX):
        raise ValueError("Original fit uses different model code, training settings, geometry or physics")
    manifest = dict(train_seeds=list(train_seeds), development_seed=DEV_SEED, records=records,
                    train_redshifts=train_z, evaluation_redshifts=eval_z, physics_identity=physics,
                    parent_protocol_sha256=protocol, fit_options={}, training_code_sha256=code_hashes,
                    source_code_sha256=archive.digest(CODE_ROOT / "sources.sha256"),
                    baseline_model_sha256=model_hash, in_sample_seeds=list(BASE_SEEDS),
                    in_sample_redshifts=list(IN_SAMPLE_Z))
    return manifest, train, dev, model_file


def verify_cache(row):
    folder = Path(row["training_cache"])
    receipt = folder / "receipt.json"
    if archive.digest(receipt) != row["training_cache_receipt"]:
        raise ValueError(f"Changed training cache receipt: {receipt}")
    seal = archive.read(receipt)
    if seal["inputs"] != row["sha256"] or set(seal["arrays"]) != set(gadi.TRAIN_ARRAYS):
        raise ValueError(f"Training cache differs from the paired snapshot: {receipt}")
    for name, expected in seal["arrays"].items():
        if archive.digest(folder / (name + ".npy")) != expected:
            raise ValueError(f"Changed training array: {folder / name}")


def load(row):
    if row["seed"] == DEV_SEED:
        if gadi.inspect(row) != row["physics_identity"]:
            raise ValueError("Development inputs changed after preparation")
        return gadi.read_arrays(row)
    return (*[np.load(Path(row["training_cache"]) / (k + ".npy"), mmap_mode="r", allow_pickle=False)
              for k in gadi.TRAIN_ARRAYS], None, None)


def score_training(train, work):
    """Score the same 12 in-sample fields for each model, after all weights are frozen."""
    weights = archive.read(work / "model.json")
    weights.pop("training_provenance")
    checksum = weights.pop("weights_sha256")
    if experiment._digest(weights) != checksum:
        raise ValueError("Fitted weight checksum differs from the model")
    rows = []
    for row in sorted(train, key=lambda r: (r["seed"], -r["redshift"])):
        seed, z = row["seed"], row["redshift"]
        if seed not in BASE_SEEDS or z not in IN_SAMPLE_Z:
            continue
        native, source, cap, teacher, _, _ = load(row)
        upper = experiment.local_bound(source, cap, z, gadi.BOX)
        field, reserve = network.predict(weights, native, source, cap, z, upper, box_len=gadi.BOX)
        scores = experiment._score(experiment.METHOD, experiment.bounded_field(field, upper), reserve,
                                   native, source, cap, teacher, upper, gadi.BOX)
        rows.append(dict(seed=seed, z=z, role="in_sample", dimension=len(cap), input_kind="coeval", **scores))
    if len(rows) != len(BASE_SEEDS) * len(IN_SAMPLE_Z):
        raise ValueError("Missing common in-sample late epochs")

    def write(stream):
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

    experiment.correction_eval.write_atomic(work / "training_late.csv", write)


def output_receipt(folder):
    return dict(outputs={name: archive.digest(folder / name) for name in PRODUCTS})


def run(root, baseline_root, size):
    if size not in SIZES:
        raise ValueError(f"Choose a training count from {SIZES}")
    if root == baseline_root or root in baseline_root.parents or baseline_root in root.parents:
        raise ValueError("The sampling root and original campaign must be separate")
    manifest, train, dev, model_file = inputs_for(root, baseline_root, size)
    final = root / "fits" / f"n{size}"
    work = final.with_name(f".n{size}-work")
    if final.exists():
        if (archive.read(final / "inputs.json") != manifest
                or archive.read(final / "outputs.json") != output_receipt(final)):
            raise ValueError(f"Published fit differs from its inputs or outputs: {final}")
        return
    archive.freeze(work / "inputs.json", manifest)
    if (work / "outputs.json").exists():
        if archive.read(work / "outputs.json") != output_receipt(work):
            raise ValueError(f"Unpublished fit has a different output checksum: {work}")
    else:
        for row in train:
            verify_cache(row)
        # For n=3, experiment.run checks the original training provenance before
        # scoring the published coefficients against the same development history.
        if size == 3:
            frozen = work / "model.json"
            if not frozen.exists():
                experiment.correction_eval.write_atomic(frozen, lambda f: f.write(model_file.read_text()))
            if archive.digest(frozen) != manifest["baseline_model_sha256"]:
                raise ValueError("Baseline coefficients differ from the original run")
        (work / "summary.json").unlink(missing_ok=True)
        experiment.run(train, dev, load, work, box_len=gadi.BOX,
                       expected_train={seed:gadi.TRAIN_EPOCHS for seed in manifest["train_seeds"]},
                       expected_eval={DEV_SEED:gadi.EVAL_EPOCHS}, seed_roles={DEV_SEED:"development"},
                       physics_identity=manifest["physics_identity"])
        score_training(train, work)
        archive.freeze(work / "outputs.json", output_receipt(work))
    work.rename(final)
    print(f"Published {size}-seed fit and paired measurements: {final}", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--baseline-root", type=Path, required=True)
    cli.add_argument("--size", type=int, choices=SIZES, required=True)
    args = cli.parse_args()
    run(args.root.resolve(), args.baseline_root.resolve(), args.size)
