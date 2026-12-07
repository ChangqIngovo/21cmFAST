"""Assemble paired native/PC fields and evaluate a fixed signed-correction model."""
import argparse
import json
import os
import tempfile
from pathlib import Path

import experiment

archive = experiment.archive
TRAIN = (77011, 77012, 77013)
EVAL = (77021, 88231, 88241)
EPOCHS = experiment.BLIND_EPOCHS


def cache_paths(seed):
    original = Path(os.environ["PC_ISLAND_CACHE"]) / f"seed{seed}"
    islands = Path(os.environ["PC_ISLAND_ROOT"]) / f"seed{seed}"
    extension = Path(os.environ["PC_CORE_ROOT"]) / "train_history" / f"seed{seed}"
    if seed in TRAIN:
        return [(original, list(experiment.prior.EPOCHS)), (islands, list(experiment.EXTRA)),
                (extension, sorted(set(EPOCHS) - set(experiment.TRAIN_EPOCHS), reverse=True))]
    if seed == 77021:
        return [(original, list(experiment.prior.EPOCHS))]
    if seed == 88231:
        return [(islands, EPOCHS)]
    return []


def generate(directory, seed, epochs):
    from run_series import run_epoch
    from series_teacher import generate as simulate

    if (directory / "completed.json").is_file():
        return
    parent, release = (Path(os.environ[name]) for name in ("PC_LATE_PARENT", "PC_LATE_V2"))
    pairs = simulate(parent, directory / "simulation", seeds=[seed], redshifts=epochs,
                     dimension=experiment.DIM, highres_dimension=384, threads=32)
    pairs = sorted(pairs, key=lambda row: -row["redshift"])
    if ([r["redshift"] for r in pairs] != epochs or len({r["initial_conditions_sha256"] for r in pairs}) != 1
            or any((r["seed"], r["dimension"], r["highres_dimension"], r["box_len"])
                   != (seed, experiment.DIM, 384, experiment.BOX) for r in pairs)):
        raise ValueError(f"Mismatch in simulated geometry, ICs or redshifts for seed {seed}")
    rows = []
    for pair in pairs:
        z = pair["redshift"]
        folder = directory / "epochs" / f"z{z:g}"
        row = run_epoch(pair, folder, release, seed, z, experiment.DIM)
        rows.append(json.loads(json.dumps(row, default=os.fspath)))
        print(f"Paired seed={seed} z={z:g}", flush=True)
    index = directory / "epoch_index.json"
    archive.freeze(index, rows)
    archive.freeze(directory / "completed.json", dict(complete=True, seed=seed,
                   output_HII_DIM=experiment.DIM, initial_conditions_sha256=pairs[0]["initial_conditions_sha256"],
                   epoch_index_sha256=archive.digest(index)))


def prepare(root, seed):
    folder = root / "inputs" / f"seed{seed}"
    plan_path = folder / "plan.json"
    if not plan_path.exists():
        existing = [[str(path), sorted(z, reverse=True)] for path, z in cache_paths(seed)
                    if (path / "completed.json").is_file()]
        found = {z for _, epochs in existing for z in epochs}
        archive.freeze(plan_path, dict(existing=existing, missing=sorted(set(EPOCHS) - found, reverse=True)))
    plan = archive.read(plan_path)
    sources = [(Path(path), epochs) for path, epochs in plan["existing"]]
    if plan["missing"]:
        generated = folder / "generated"
        generate(generated, seed, plan["missing"])
        sources.append((generated, plan["missing"]))
    split = "train" if seed in TRAIN else "evaluation"
    rows = sorted((r for directory, epochs in sources
                   for r in archive.indexed_records(directory, split, seed, epochs)), key=lambda r: -r["redshift"])
    if [r["redshift"] for r in rows] != EPOCHS or len({r["initial_conditions_sha256"] for r in rows}) != 1:
        raise ValueError(f"Inconsistent initial conditions or incomplete redshift history for seed {seed}")
    archive.freeze(folder / "records.json", rows)


def evaluate(root):
    experiment.prior.use_checkout()
    from research.pc_analytic_emulator.late_campaign.island_runtime import correction_eval
    from highres_transfer import FROZEN, __file__ as transfer_source
    from research.pc_analytic_emulator import late_candidate as reference

    def records(seeds):
        return [{**row, **{k: Path(row[k]) for k in experiment.prior.FIELD_KEYS}}
                for seed in seeds for row in archive.read(root / "inputs" / f"seed{seed}" / "records.json")]

    training, evaluation = records(TRAIN), records(EVAL)
    first = training[0]
    identity, _, _ = reference.snapshot_identity(first["native"], first["emulator"], z=first["redshift"],
                     n=experiment.DIM, box=experiment.BOX, expected_seed=first["seed"])
    if (identity["v2_transfer_sha256"] != archive.digest(transfer_source) or identity["v2"] != FROZEN):
        raise ValueError("The archived baseline differs from the prepared native-only frozen-v2 runtime")

    def load_pair(row):
        build, inputs, baseline, teacher = reference.labeled(row, experiment.DIM, experiment.BOX)
        if build != identity:
            raise ValueError(f"Mixed native or frozen-v2 physics at seed={row['seed']} z={row['redshift']:g}")
        return (inputs["native_es_xHI"], inputs["source"], inputs["capacity"], teacher,
                baseline["xHI"], float(baseline["predicted_unabsorbed_photons"].item()))

    reports = root / "reports"
    record_hashes = {str(s): archive.digest(root / "inputs" / f"seed{s}" / "records.json") for s in (*TRAIN, *EVAL)}

    def checks(folder):
        return dict(record_hashes=record_hashes, implementation_sha256=archive.digest(root / "code" / "sources.sha256"),
                    outputs={name: archive.digest(folder / name) for name in ("model.json", "rows.csv", "summary.json")})

    if reports.exists():
        if archive.read(reports / "outputs.json") != checks(reports):
            raise ValueError(f"Published correction results failed their checksum: {reports}")
        return
    with tempfile.TemporaryDirectory(prefix=".analysis-", dir=root) as stage:
        target = Path(stage) / "reports"
        correction_eval.run(training, evaluation, load_pair, target, native_physics_identity=identity,
                            box_len=experiment.BOX, expected_eval={s: EPOCHS for s in EVAL}, budget_label="frozen_v2")
        archive.freeze(target / "outputs.json", checks(target))
        target.rename(reports)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--root", type=Path, required=True)
    cli.add_argument("--seed", type=int, choices=(*TRAIN, *EVAL))
    args = cli.parse_args()
    if args.seed is None:
        evaluate(args.root.resolve())
    else:
        prepare(args.root.resolve(), args.seed)
