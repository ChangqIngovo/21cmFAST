"""Complete each existing L256 training realization on the same 46-epoch grid as evaluation."""
import argparse
import json
import os
from pathlib import Path

if __package__:
    from . import experiment
else:
    import experiment


def _directory(training_root, island_root, seed):
    if seed not in experiment.TRAIN:
        raise ValueError(f"Seed {seed} is outside the training split")
    root = experiment.output_root(training_root)
    old = Path(island_root).resolve()
    if root.is_relative_to(old) or old.is_relative_to(root):
        raise ValueError("Training output must be separate from the old island archive")
    return root / "train_history" / f"seed{seed}"


def _missing(original):
    z = [row["redshift"] for row in original]
    if z != experiment.TRAIN_EPOCHS:
        raise ValueError("Expected the original ten verified training epochs")
    return sorted(set(experiment.BLIND_EPOCHS) - set(z), reverse=True)


def _assemble(directory, seed, original):
    extra = list(experiment.archive.indexed_records(directory, "train", seed, _missing(original)))
    all_rows = sorted([*original, *extra], key=lambda r: -r["redshift"])
    ic = {r["initial_conditions_sha256"] for r in all_rows}
    if (len(ic) != 1 or [r["redshift"] for r in all_rows] != experiment.BLIND_EPOCHS
            or any(r["seed"] != seed or r["split"] != "train" for r in all_rows)):
        raise ValueError(f"Training inputs differ in redshift, split, or initial conditions for {seed}")
    for row in all_rows:
        for key in experiment.prior.FIELD_KEYS:
            row[key] = Path(row[key])
    receipt = dict(seed=seed, initial_conditions_sha256=ic.pop(), reused=len(original), generated=len(extra),
                   epochs=[dict(z=r["redshift"], fields_sha256=r["sha256"]) for r in all_rows])
    return all_rows, receipt


def read_records(training_root, island_root, seed):
    directory = _directory(training_root, island_root, seed)
    original = experiment.records(island_root, seed)
    rows, receipt = _assemble(directory, seed, original)
    if experiment.archive.read(directory / "full_history.json") != receipt:
        raise ValueError(f"Frozen training history differs from its source fields, seed {seed}")
    return rows


def full_records(training_root, island_root, seed):
    directory = _directory(training_root, island_root, seed)
    original = experiment.records(island_root, seed)
    missing = _missing(original)
    with experiment.prior.locked(directory / "generation.lock"):
        if not (directory / "completed.json").is_file():
            from run_series import run_epoch

            # The established coeval generator resumes individual native and teacher epochs.
            native = experiment.native_rows(directory, seed, missing)
            items = []
            for snap in native:
                z = snap["redshift"]
                epoch_dir = directory / "epochs" / f"z{z:g}"
                checkpoint = epoch_dir / "index.json"
                if checkpoint.is_file():
                    item = experiment.archive.read(checkpoint)
                else:
                    item = run_epoch(snap, epoch_dir, Path(os.environ["PC_LATE_V2"]).resolve(),
                                     seed, z, experiment.DIM)
                    item = json.loads(json.dumps(item, default=os.fspath))
                if (item["seed"], item["redshift"]) != (seed, z):
                    raise ValueError(f"Wrong frozen-v2 epoch for {seed}: {z}")
                experiment.archive.freeze(checkpoint, item)
                items.append(item)
                print(f"Full-history training seed {seed} paired at z={z:g}", flush=True)
            index = directory / "epoch_index.json"
            experiment.archive.freeze(index, items)
            experiment.archive.freeze(directory / "completed.json", dict(
                complete=True, seed=seed, output_HII_DIM=experiment.DIM,
                initial_conditions_sha256=native[0]["initial_conditions_sha256"],
                epoch_index_sha256=experiment.archive.digest(index)))
        rows, receipt = _assemble(directory, seed, original)
        experiment.archive.freeze(directory / "full_history.json", receipt)
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, required=True)
    parser.add_argument("--island-root", type=Path, required=True)
    parser.add_argument("--seed", type=int, choices=experiment.TRAIN, required=True)
    args = parser.parse_args()
    records = full_records(args.root, args.island_root, args.seed)
    print(f"Training seed {args.seed}: {len(records)} verified fields", flush=True)
