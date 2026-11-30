"""Prepare coeval native/teacher pairs and fit the native-only neural emulator."""
import argparse
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import numpy as np

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN / "island_runtime"))
import correction_gadi as prior

archive = prior.archive
TRAIN, EVAL = prior.TRAIN, prior.EVAL
TRAIN_EPOCHS = prior.EPOCHS
EVAL_EPOCHS = sorted(set(TRAIN_EPOCHS) | {6.325, 6.275}, reverse=True)
BOX, DIM = prior.experiment.BOX, prior.experiment.DIM
TRAIN_ARRAYS = ("native", "source", "capacity", "truth")
ROLES = {77021: "regression", 88231: "development", 88241: "blind"}
TEACHER_TRANSPORT = dict(directions=96, exposure_steps=32, transport_mode="characteristic",
                         boundary="source_periodic_cube")


def epochs_for(seed):
    return TRAIN_EPOCHS if seed in TRAIN else EVAL_EPOCHS


def check_transport(actual):
    found = {k: actual.get(k) for k in TEACHER_TRANSPORT}
    if found != TEACHER_TRANSPORT:
        raise ValueError(f"The chronology model requires {TEACHER_TRANSPORT}; teacher records {found}")


def teacher_design(seed):
    from highres_teacher import teacher_config
    parent = Path(os.environ["PC_LATE_PARENT"])
    settings, _ = teacher_config(parent, [seed], epochs_for(seed), dimension=DIM, highres_dimension=384, threads=32)
    check_transport(settings["analytic"])
    return archive.digest(parent / "evaluation" / "protocol.json")


class MissingTeacherProvenance(ValueError):
    pass


def attest_teacher(row, protocol_hash):
    path = Path(row["pc_teacher"])
    candidates = [path.with_name("teacher_receipt.json"), path.with_name("receipt.json")]
    for origin in candidates:
        if not origin.is_file():
            continue
        receipt = archive.read(origin)
        if "fields.npz" not in receipt.get("files", {}):
            continue
        if receipt["files"]["fields.npz"] != row["sha256"]["pc_teacher"]:
            raise ValueError(f"Teacher field differs from its physical receipt: {origin}")
        record = receipt["record"]
        if (record["seed"], record["redshift"]) != (row["seed"], row["redshift"]):
            raise ValueError(f"Teacher receipt is from a different snapshot: {origin}")
        check_transport(receipt["identity"]["campaign"]["configuration"]["analytic"])
        check_transport(record["solver_audit"])
        return dict(kind="snapshot_receipt", sha256=archive.digest(origin))
    # The upstream fresh generator validates the parent signature for every sample.
    if row.get("generated_teacher_protocol") == protocol_hash:
        return dict(kind="audited_generation", sha256=protocol_hash)
    # Older campaign layouts bind indexed field hashes to the frozen parent protocol.
    for directory in path.parents:
        protocol = directory / "protocol.json"
        if protocol.is_file() and archive.read(protocol).get("parent_protocol") == protocol_hash:
            return dict(kind="archived_parent_protocol", sha256=archive.digest(protocol))
    raise MissingTeacherProvenance(f"Cannot verify 32-step teacher provenance for {path}")


def choose_sources(seed):
    required = set(epochs_for(seed))
    correction = Path(os.environ["PC_CORRECTION_ROOT"])
    manifest = correction / "inputs" / f"seed{seed}" / "records.json"
    receipt = correction / "jobs" / f"prepare_{seed}.sha256"
    if manifest.is_file() and receipt.is_file():
        expected = {name: digest for digest, name in
                    (line.split(maxsplit=1) for line in receipt.read_text().splitlines())}
        if archive.digest(manifest) != expected.get(str(manifest.relative_to(correction))):
            raise ValueError(f"Changed correction campaign record list: {manifest}")
        known = archive.read(manifest)
        if any(r["seed"] != seed for r in known) or len({r["redshift"] for r in known}) != len(known):
            raise ValueError(f"Wrong seed or duplicate redshift in correction campaign: {manifest}")
        present = {r["redshift"] for r in known}
        return dict(record_list=str(manifest), sha256=archive.digest(manifest),
                    missing=sorted(required - present, reverse=True))
    sources = [[str(path), sorted(epochs, reverse=True)] for path, epochs in prior.cache_paths(seed)
               if (path / "completed.json").is_file()]
    reused = {z for _, epochs in sources for z in epochs}
    return dict(sources=sources, missing=sorted(required-reused, reverse=True))


def assemble(plan, seed, folder, protocol_hash):
    if "record_list" in plan:
        path = Path(plan["record_list"])
        if archive.digest(path) != plan["sha256"]:
            raise ValueError(f"Source records changed after initial preparation: {path}")
        required = set(epochs_for(seed))
        rows = [r for r in archive.read(path) if r["redshift"] in required]
    else:
        rows = [row for name, epochs in plan["sources"]
                for row in archive.indexed_records(Path(name), "train" if seed in TRAIN else "evaluation", seed, epochs)]
    if plan["missing"]:
        from research.pc_analytic_emulator.late_campaign.neural_runtime.teacher_audit import generate
        generated = generate(Path(os.environ["PC_LATE_PARENT"]), folder / "simulation", seeds=[seed],
                             redshifts=plan["missing"], dimension=DIM, highres_dimension=384, threads=32)
        for row in generated:
            if (row["dimension"], row["highres_dimension"], row["box_len"]) != (DIM, 384, BOX):
                raise ValueError("New teacher has the wrong geometry")
            rows.append(dict(seed=row["seed"], redshift=row["redshift"], native=str(row["native_directory"] / "source.npz"),
                             pc_teacher=str(row["teacher_fields"]), initial_conditions_sha256=row["initial_conditions_sha256"],
                             generated_teacher_protocol=protocol_hash,
                             sha256={"native": row["native_sha256"]["source.npz"], "pc_teacher": row["teacher_sha256"]}))
    return rows


def inspect(row):
    """Verify container hashes and isolate the common native physics from seed/redshift."""
    from research.pc_analytic_emulator.late_campaign.neural_runtime.serve import physics_identity
    for key in ("native", "pc_teacher", "emulator"):
        if key in row and archive.digest(Path(row[key])) != row["sha256"][key]:
            raise ValueError(f"Changed paired {key} field at {row[key]}")
    native = Path(row["native"])
    meta = archive.read(native.with_name("native.json"))
    opts = meta["identity"]["inputs"]
    seed = opts["random_seed"]
    sim = opts["simulation_options"]
    if ((seed, meta["identity"]["redshift"], meta["initial_conditions_sha256"])
            != (row["seed"], row["redshift"], row["initial_conditions_sha256"])
            or (sim["HII_DIM"], sim["DIM"], sim["BOX_LEN"]) != (DIM, 384, BOX)):
        raise ValueError(f"Native realization or geometry mismatch: {native}")
    return physics_identity(meta)


def read_arrays(row):
    from research.pc_analytic_emulator import late_candidate as reference
    from research.pc_analytic_emulator.predict import _read_inputs
    native, z = Path(row["native"]), row["redshift"]
    if "emulator" in row:
        # Archived baselines are comparison fields paired with these native inputs.
        # Their release and saved physical ledger are verified by snapshot().
        _, inputs, base, _ = reference.snapshot(native, Path(row["emulator"]), z=z, n=DIM, box=BOX,
                                                expected_seed=row["seed"])
        frozen, reserve = base["xHI"], float(base["predicted_unabsorbed_photons"])
    else:
        inputs, _ = _read_inputs(native)
        frozen, reserve = None, None
    with np.load(row["pc_teacher"], allow_pickle=False) as f:
        if any(not np.array_equal(f[key], a) for key, a in inputs.items()):
            raise ValueError(f"Teacher and native grids differ at {row['pc_teacher']}")
        truth = f["teacher_xHI"]
    if truth.shape != (DIM,)*3 or not np.isfinite(truth).all() or truth.min() < 0 or truth.max() > 1:
        raise ValueError(f"Invalid reference neutral fraction: {row['pc_teacher']}")
    return inputs["native_es_xHI"], inputs["source"], inputs["capacity"], truth, frozen, reserve


def cache_training(row, dest):
    # Repeated SGD passes read memory-mapped cubes. Preserve their on-disk dtype.
    if not dest.is_dir():
        dest.parent.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=dest.parent) as tmp:
            stage = Path(tmp) / "fields"
            stage.mkdir()
            for name, array in zip(TRAIN_ARRAYS, read_arrays(row)[:4]):
                np.save(stage / (name + ".npy"), array, allow_pickle=False)
            hashes = {name: archive.digest(stage / (name + ".npy")) for name in TRAIN_ARRAYS}
            archive.freeze(stage / "receipt.json", dict(inputs=row["sha256"], arrays=hashes))
            stage.rename(dest)
    seal = archive.read(dest / "receipt.json")
    if seal["inputs"] != row["sha256"] or set(seal["arrays"]) != set(TRAIN_ARRAYS):
        raise ValueError(f"Training cache does not match source records at {dest}")
    row["training_cache"] = str(dest)
    row["training_cache_receipt"] = archive.digest(dest / "receipt.json")


def prepare(root, seed):
    folder = root / "inputs" / f"seed{seed}"
    plan_path = folder / "plan.json"
    if not plan_path.is_file():
        archive.freeze(plan_path, choose_sources(seed))
    protocol_hash = teacher_design(seed)
    rows = sorted(assemble(archive.read(plan_path), seed, folder, protocol_hash), key=lambda r:-r["redshift"])
    if ([r["redshift"] for r in rows] != epochs_for(seed) or any(r["seed"] != seed for r in rows)
            or len({r["initial_conditions_sha256"] for r in rows}) != 1):
        raise ValueError(f"Incomplete or mixed full history for seed {seed}")
    # A portable cache can retain the paired field but omit its original physics
    # receipt. Regenerate only those labels with the pinned reference solver.
    proofs, missing = {}, []
    for r in rows:
        try:
            proofs[r["redshift"]] = attest_teacher(r, protocol_hash)
        except MissingTeacherProvenance:
            missing.append(r["redshift"])
    if missing:
        print(f"Regenerating teacher provenance: seed={seed} redshifts={missing}", flush=True)
        fresh = assemble(dict(sources=[], missing=missing), seed, folder / "verified_teacher", protocol_hash)
        generated = {r["redshift"]: r for r in fresh}
        if len(fresh) != len(missing) or set(generated) != set(missing):
            raise ValueError("Verified teacher regeneration returned incomplete redshifts")
        for i, old in enumerate(rows):
            z = old["redshift"]
            if z not in generated:
                continue
            new = generated[z]
            if new["seed"] != seed or new["initial_conditions_sha256"] != old["initial_conditions_sha256"]:
                raise ValueError("Teacher regeneration produced different initial conditions")
            if new["sha256"]["native"] == old["sha256"]["native"] and "emulator" in old:
                new.update(native=old["native"], emulator=old["emulator"])
                new["sha256"]["emulator"] = old["sha256"]["emulator"]
            rows[i] = new
            proofs[z] = attest_teacher(new, protocol_hash)
    from research.pc_analytic_emulator.late_campaign.neural_runtime import field
    from research.pc_analytic_emulator.late_candidate import local_bound
    from research.pc_analytic_emulator.predict import _read_inputs
    for r in rows:
        proof = proofs[r["redshift"]]
        r["teacher_transport"] = dict(TEACHER_TRANSPORT, provenance=proof, parent_protocol_sha256=protocol_hash)
        r["sha256"]["teacher_provenance"] = proof["sha256"]
        r["physics_identity"] = inspect(r)
        if seed in TRAIN:
            cache_training(r, folder / "training" / f"z{r['redshift']:g}")
        if os.environ.get("PC_NEURAL_EXPOSURE_CACHE"):
            # Deterministic native-only inputs, including for held-out seeds.
            inputs, _ = _read_inputs(Path(r["native"]))
            s, c = (np.asarray(inputs[k], dtype=np.float64) for k in ("source", "capacity"))
            u = local_bound(s, c, r["redshift"], BOX)
            context = field.exposure(s, c)
            # Prime only the two expensive angular contexts. The sparse chronology
            # regression runs once, during fitting or scoring, against the warm onset.
            load, near, far, onset, _ = context
            q = np.average(np.clip(1. - load - near - far, 0., u), weights=c)
            if 0. < q < .06:
                field._continue(s, c, onset)
            print(f"Native exposure ready: seed={seed} z={r['redshift']:g}", flush=True)
    archive.freeze(folder / "records.json", rows)


def run(root):
    from research.pc_analytic_emulator.late_campaign.neural_runtime import experiment
    source_hash = archive.digest(Path(__file__).resolve().parents[4] / "sources.sha256")
    def records(seeds):
        return [r for s in seeds for r in archive.read(root / "inputs" / f"seed{s}" / "records.json")]
    training, evaluation = records(TRAIN), records(EVAL)
    identity = training[0]["physics_identity"]
    parent_protocol = archive.digest(Path(os.environ["PC_LATE_PARENT"]) / "evaluation" / "protocol.json")
    if any(row["teacher_transport"]["parent_protocol_sha256"] != parent_protocol
           for row in (*training, *evaluation)):
        raise ValueError("Campaign teacher protocol differs between prepared snapshots")
    if any(row["physics_identity"] != identity for row in (*training, *evaluation)):
        raise ValueError("Campaign mixes different native physics")
    inputs = {str(s):archive.digest(root / "inputs" / f"seed{s}" / "records.json") for s in (*TRAIN, *EVAL)}
    def receipt(folder):
        return dict(records=inputs, code=source_hash,
                    outputs={name:archive.digest(folder / name) for name in ("model.json","rows.csv","shells.csv","summary.json","inputs.json")})
    final = root / "reports"
    if final.exists():
        if archive.read(final / "outputs.json") != receipt(final):
            raise ValueError("Published neural evaluation failed its checksum")
        return
    for row in training:
        folder = Path(row["training_cache"])
        if archive.digest(folder / "receipt.json") != row["training_cache_receipt"]:
            raise ValueError(f"Changed training cache receipt: {folder}")
        for name, digest in archive.read(folder / "receipt.json")["arrays"].items():
            if archive.digest(folder / (name + ".npy")) != digest:
                raise ValueError(f"Changed training array: {folder}/{name}.npy")
    def load(row):
        if row["seed"] in TRAIN:
            folder = Path(row["training_cache"])
            return (*[np.load(folder / (k + ".npy"), mmap_mode="r", allow_pickle=False) for k in TRAIN_ARRAYS], None, None)
        if inspect(row) != identity:
            raise ValueError("Evaluation inputs have changed")
        return read_arrays(row)

    work = root / "analysis-work"
    archive.freeze(work / "inputs.json", dict(records=inputs, code=source_hash,
                                              train_redshifts=TRAIN_EPOCHS, evaluation_redshifts=EVAL_EPOCHS,
                                              teacher_transport=TEACHER_TRANSPORT, parent_protocol_sha256=parent_protocol))
    if (work / "outputs.json").is_file():
        if archive.read(work / "outputs.json") != receipt(work):
            raise ValueError("Unpublished neural reports failed their checksum")
    else:
        # An interruption between scoring and writing the receipt can leave an
        # unsealed summary. Re-score the already checkpointed fit in that case.
        (work / "summary.json").unlink(missing_ok=True)
        experiment.run(training, evaluation, load, work, box_len=BOX, expected_train={s:TRAIN_EPOCHS for s in TRAIN},
                       expected_eval={s:EVAL_EPOCHS for s in EVAL}, seed_roles=ROLES, physics_identity=identity)
        archive.freeze(work / "outputs.json", receipt(work))
    work.rename(final)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--seed", type=int, choices=(*TRAIN, *EVAL))
    args = cli.parse_args()
    prior.experiment.prior.use_checkout()
    if args.seed is None:
        run(args.root.resolve())
    else:
        prepare(args.root.resolve(), args.seed)
