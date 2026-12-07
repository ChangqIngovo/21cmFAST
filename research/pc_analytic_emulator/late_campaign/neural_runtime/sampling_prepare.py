"""Prepare independent training histories for the fixed-network sampling experiment."""
import argparse
import os
from pathlib import Path

import numpy as np

if __package__:
    from . import gadi, sampling_design
else:  # Direct invocation by PBS.
    import gadi
    import sampling_design


def _reference_design(source_root, parent, seed):
    """Bind the new simulation to the completed original experiment before running it."""
    from highres_teacher import teacher_config

    archive = gadi.archive
    inputs_path = source_root / "reports" / "inputs.json"
    completed = source_root / "jobs" / "evaluate_0.sha256"
    sealed = {name: digest for digest, name in
              (line.split(maxsplit=1) for line in completed.read_text().splitlines())}
    inputs_hash = archive.digest(inputs_path)
    if sealed.get("reports/inputs.json") != inputs_hash:
        raise ValueError("Original neural input manifest differs from its evaluation receipt")
    inputs = archive.read(inputs_path)
    protocol = archive.digest(parent / "evaluation" / "protocol.json")
    epochs = list(gadi.TRAIN_EPOCHS)
    if (inputs["parent_protocol_sha256"] != protocol or inputs["train_redshifts"] != epochs
            or inputs["teacher_transport"] != gadi.TEACHER_TRANSPORT):
        raise ValueError("Original teacher protocol, transport or training redshift grid differs")

    anchor = sampling_design.BASE_SEEDS[0]
    records_path = source_root / "inputs" / f"seed{anchor}" / "records.json"
    if archive.digest(records_path) != inputs["records"][str(anchor)]:
        raise ValueError("Original training manifest differs from its evaluated inputs")
    records = archive.read(records_path)
    if [r["redshift"] for r in records] != epochs or any(r["seed"] != anchor for r in records):
        raise ValueError("Invalid original training history")
    identity = records[0]["physics_identity"]
    if (not identity.get("native_physics") or not identity.get("native_extension_sha256")
            or any(r["physics_identity"] != identity for r in records)):
        raise ValueError("Original training history contains inconsistent native physics")
    config, _ = teacher_config(parent, [seed], epochs, dimension=gadi.DIM, highres_dimension=384, threads=32)
    if ((config["dimension"], config["highres_dimension"], config["box_len"]) != (gadi.DIM, 384, gadi.BOX)
            or config["redshifts"] != epochs or config["seeds"] != [seed]):
        raise ValueError("New training geometry, redshift grid or seed differs from the sampling design")
    gadi.check_transport(config["analytic"])
    return dict(seed=seed, split="train", sources=[], missing=epochs, original_inputs_sha256=inputs_hash,
                parent_protocol_sha256=protocol, physics_identity=identity)


def _warm_exposure(row):
    from research.pc_analytic_emulator.late_candidate import local_bound
    from research.pc_analytic_emulator.late_campaign.neural_runtime import field

    cache = Path(row["training_cache"])
    s, c = (np.asarray(np.load(cache / (key + ".npy"), mmap_mode="r", allow_pickle=False),
                       dtype=np.float64) for key in ("source", "capacity"))
    upper = local_bound(s, c, row["redshift"], gadi.BOX)
    load, near, far, onset, _ = field.exposure(s, c)
    neutral_mass = np.average(np.clip(1. - load - near - far, 0., upper), weights=c)
    if 0. < neutral_mass < .06:
        field._continue(s, c, onset)
    print(f"Native exposure ready: seed={row['seed']} z={row['redshift']:g}", flush=True)


def prepare(root, source_root, seed):
    if seed not in sampling_design.EXTRA_TRAIN_SEEDS:
        raise ValueError(f"Seed {seed} is outside the added training set")
    root, source_root = Path(root).resolve(), Path(source_root).resolve()
    if root.is_relative_to(source_root) or source_root.is_relative_to(root):
        raise ValueError("Use separate original and sampling run directories")
    parent = Path(os.environ["PC_LATE_PARENT"]).resolve()
    plan = _reference_design(source_root, parent, seed)
    folder = root / "inputs" / f"seed{seed}"
    gadi.archive.freeze(folder / "plan.json", plan)
    protocol = plan["parent_protocol_sha256"]
    # No source index from a prior evaluation is eligible. assemble() re-audits
    # the saved simulation at this destination on retry, under the same plan.
    rows = sorted(gadi.assemble(plan, seed, folder, protocol), key=lambda row: -row["redshift"])
    if (any(r["seed"] != seed for r in rows) or [r["redshift"] for r in rows] != plan["missing"]
            or len({r["initial_conditions_sha256"] for r in rows}) != 1
            or not rows[0]["initial_conditions_sha256"]):
        raise ValueError(f"New training seed {seed} has missing epochs or inconsistent initial conditions")
    for row in rows:
        proof = gadi.attest_teacher(row, protocol)
        row["teacher_transport"] = dict(gadi.TEACHER_TRANSPORT, provenance=proof, parent_protocol_sha256=protocol)
        row["sha256"]["teacher_provenance"] = proof["sha256"]
        row["physics_identity"] = gadi.inspect(row)
        if row["physics_identity"] != plan["physics_identity"]:
            raise ValueError(f"New native physics differs from the original run: seed={seed} z={row['redshift']}")
        cache = folder / "training" / f"z{row['redshift']:g}"
        existing = cache.is_dir()
        gadi.cache_training(row, cache)
        if existing:
            for name, digest in gadi.archive.read(cache / "receipt.json")["arrays"].items():
                if gadi.archive.digest(cache / (name + ".npy")) != digest:
                    raise ValueError(f"Changed training cache array: {cache}/{name}.npy")
        if os.environ.get("PC_NEURAL_EXPOSURE_CACHE"):
            _warm_exposure(row)
    gadi.archive.freeze(folder / "records.json", rows)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--source-root", type=Path, required=True)
    cli.add_argument("--seed", type=int, choices=sampling_design.EXTRA_TRAIN_SEEDS, required=True)
    args = cli.parse_args()
    gadi.prior.experiment.prior.use_checkout()
    prepare(args.root, args.source_root, args.seed)
