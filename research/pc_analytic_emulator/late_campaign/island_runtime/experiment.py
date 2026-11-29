"""Prepare matched L256 fields and freeze the island correction on development seeds."""
import argparse
import json
import os
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

CAMPAIGN = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(CAMPAIGN))
import campaign as archive
from verify_runtime import prepare as prior

TRAIN = prior.TRAIN
KNOWN = (prior.VALIDATION, prior.REGRESSION)
BLIND = (88231, 88232)
EXTRA = (6.4, 6.35, 6.3, 6.2, 6.15, 6.1)
TRAIN_EPOCHS = sorted((*prior.EPOCHS, *EXTRA), reverse=True)
BLIND_EPOCHS = sorted(set(archive.COARSE) | {i / 10 for i in range(60, 71)}
                      | {6.35, 6.25, 6.15}, reverse=True)
BOX = 256.
DIM = 128
PRIMARY = "ordinal"


def cache():
    return Path(os.environ["PC_ISLAND_CACHE"]).resolve()


def output_root(root):
    root = Path(root).resolve()
    sources = [cache()]
    if not CAMPAIGN.is_relative_to(root / "code"):
        sources.append(CAMPAIGN)
    for name in ("PC_LATE_PARENT", "PC_LATE_SERIES", "PC_LATE_V2", "PC_LATE_REGRESSION"):
        if name in os.environ:
            sources.append(Path(os.environ[name]).resolve())
    if any(source.is_relative_to(root) or root.is_relative_to(source) for source in sources):
        raise ValueError("Output must be separate from archived data and checked-out code")
    return root


def generated_epochs(seed):
    if seed in TRAIN:
        return list(EXTRA)
    if seed in BLIND:
        return BLIND_EPOCHS
    raise ValueError(f"No new simulation is scheduled for seed {seed}")


def records(root, seed):
    """Verify the paired files in their originating archive before combining epochs."""
    root = output_root(root)
    if seed in KNOWN:
        return prior.records(cache(), seed)
    epochs = generated_epochs(seed)
    split = "train" if seed in TRAIN else "blind"
    rows = list(archive.indexed_records(root / f"seed{seed}", split, seed, epochs))
    for row in rows:
        for key in prior.FIELD_KEYS:
            row[key] = Path(row[key])
    if seed in TRAIN:
        rows.extend(prior.records(cache(), seed))
    rows.sort(key=lambda row: -row["redshift"])
    expected = TRAIN_EPOCHS if seed in TRAIN else BLIND_EPOCHS
    if ([row["redshift"] for row in rows] != expected or
            len({row["initial_conditions_sha256"] for row in rows}) != 1):
        raise ValueError(f"Incomplete series or inconsistent initial conditions for {seed}")
    return rows


def native_rows(out, seed, epochs):
    checkpoint = out / "native_and_teacher.json"
    if not checkpoint.is_file():
        from series_teacher import generate as generate_coeval

        generated = generate_coeval(Path(os.environ["PC_LATE_PARENT"]).resolve(), out / "simulation",
                                    seeds=[seed], redshifts=epochs, dimension=DIM,
                                    highres_dimension=384, threads=32)
        rows = json.loads(json.dumps(sorted(generated, key=lambda r: -r["redshift"]), default=os.fspath))
    else:
        rows = archive.read(checkpoint)
    initials = {r["initial_conditions_sha256"] for r in rows}
    if ([r["redshift"] for r in rows] != epochs or len(initials) != 1 or
            any((r["seed"], r["dimension"], r["highres_dimension"], r["box_len"])
                != (seed, DIM, 384, BOX) for r in rows)):
        raise ValueError(f"Unpaired native and PC fields for seed {seed}")
    if seed in TRAIN:
        old = archive.read(cache() / f"seed{seed}" / "completed.json")
        if old["initial_conditions_sha256"] not in initials:
            raise ValueError(f"New redshifts for {seed} use different initial conditions from archived fields")
    archive.freeze(checkpoint, rows)
    return rows


def generate(root, seed):
    """Resume one coeval history and its independently checkpointed frozen-v2 epochs."""
    from run_series import run_epoch

    root = output_root(root)
    epochs = generated_epochs(seed)
    out = root / f"seed{seed}"
    with prior.locked(out / "generation.lock"):
        if (out / "completed.json").exists():
            records(root, seed)
            return
        rows = native_rows(out, seed, epochs)
        items = []
        for row in rows:
            z = row["redshift"]
            folder = out / "epochs" / f"z{z:g}"
            index = folder / "index.json"
            if index.exists():
                item = archive.read(index)
            else:
                item = run_epoch(row, folder, Path(os.environ["PC_LATE_V2"]).resolve(), seed, z, DIM)
                item = json.loads(json.dumps(item, default=os.fspath))
            if (item["seed"], item["redshift"]) != (seed, z):
                raise ValueError(f"Wrong frozen-v2 epoch for {seed} at {z}")
            archive.freeze(index, item)
            items.append(item)
            print(f"Paired seed {seed} z={z:g}", flush=True)
        index = out / "epoch_index.json"
        archive.freeze(index, items)
        archive.freeze(out / "completed.json", dict(complete=True, seed=seed, output_HII_DIM=DIM,
                       initial_conditions_sha256=rows[0]["initial_conditions_sha256"],
                       epoch_index_sha256=archive.digest(index)))
        records(root, seed)


def code_hashes():
    return {name: archive.digest(Path(__file__).with_name(name))
            for name in ("experiment.py", "model.py", "inventory.py")}


def preserve_parents(folder, paths, previous):
    """Copy the verified numerical weights byte-for-byte for independent serving."""
    sources = {**paths, "freeze": previous}
    dest = folder / "parents"
    if not dest.exists():
        with TemporaryDirectory(dir=folder) as tmp:
            stage = Path(tmp) / "parents"
            stage.mkdir()
            for name, source in sources.items():
                shutil.copyfile(source, stage / (name + ".json"))
            os.rename(stage, dest)
    for name, source in sources.items():
        if archive.digest(dest / (name + ".json")) != archive.digest(source):
            raise ValueError(f"Changed prior artifact: {name}")


def frozen(root):
    """Load verified prior models, frozen correction, and the training receipt."""
    prior.use_checkout()
    from research.pc_analytic_emulator.sweep_models import inference

    folder = Path(root).resolve() / "models"
    seal = archive.read(folder / "freeze.json")
    paths = {name: folder / "parents" / (name + ".json") for name in prior.MODELS}
    if (seal["schema"] != "neutral-island-fit-v1" or seal["primary"] != PRIMARY
            or seal["code_sha256"] != code_hashes()
            or seal["training_manifest_sha256"] != archive.digest(folder / "training_manifest.json")
            or seal["island_weights_sha256"] != archive.digest(folder / "island_weights.json")
            or seal["prior_freeze_sha256"] != archive.digest(folder / "parents" / "freeze.json")
            or seal["prior_sha256"] != {name: archive.digest(p) for name, p in paths.items()}):
        raise ValueError("Frozen island weights, training provenance or implementation changed")
    parents = {name: inference.load(path) for name, path in paths.items()}
    return parents, archive.read(folder / "island_weights.json"), seal


def fit(root):
    prior.use_checkout()
    from research.pc_analytic_emulator import late_candidate as ref
    from research.pc_analytic_emulator.sweep_models import inference, search
    from island_runtime import model

    root = output_root(root)
    folder = root / "models"
    with prior.locked(folder / "fit.lock"):
        if (folder / "freeze.json").is_file():
            return frozen(root)
        paths = prior.frozen(cache())
        anchor = inference.load(paths["wavelet_mlp"])
        rows = [row for seed in TRAIN for row in records(root, seed)]
        initials = {str(r["seed"]): r["initial_conditions_sha256"] for r in rows}
        previous = cache() / "models" / "freeze.json"
        if (len(set(initials.values())) != len(TRAIN)
                or initials != archive.read(previous)["training_initial_conditions_sha256"]
                or any(row["split"] != "train" for row in rows)):
            raise ValueError("Expanded training fields differ from the preregistered training realizations")
        preserve_parents(folder, paths, previous)
        manifest = folder / "training_manifest.json"
        specs = [{**row, **{k: str(row[k]) for k in prior.FIELD_KEYS}} for row in rows]
        archive.freeze(manifest, dict(box_len=BOX, dimension=DIM, records=specs))

        def examples():
            for row in rows:
                seed, z = row["seed"], row["redshift"]
                inputs, base, truth = search.checked(row, anchor["incumbent"])
                wave = inference.predict(anchor, inputs, base, redshift=z, box_len=BOX)
                print(f"Island training example seed={seed} z={z:g}", flush=True)
                yield seed, z, inputs, base, wave, truth

        weights_path = folder / "island_weights.json"
        weights = model.fit(examples(), box_len=BOX)
        ref.write_json(weights_path, weights, immutable=True)
        seal = dict(schema="neutral-island-fit-v1", primary=PRIMARY, ranking_ablation="anchor_rank",
                    code_sha256=code_hashes(), training_manifest_sha256=archive.digest(manifest),
                    island_weights_sha256=archive.digest(weights_path), prior_freeze_sha256=archive.digest(previous),
                    prior_sha256={name: archive.digest(path) for name,path in paths.items()},
                    training_seeds=list(TRAIN), training_epochs=TRAIN_EPOCHS, training_snapshots=len(rows),
                    training_initial_conditions_sha256=initials, diagnostic_seeds=list(KNOWN),
                    independent_seeds=list(BLIND), independent_epochs=BLIND_EPOCHS,
                    endpoint_anchor="wavelet_mlp", selected_using_evaluation_seeds=False)
        ref.write_json(folder / "freeze.json", seal, immutable=True)
        return frozen(root)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    sub = cli.add_subparsers(dest="stage", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--seed", required=True, type=int, choices=(*TRAIN, *BLIND))
    train = sub.add_parser("fit")
    for cmd in (gen, train):
        cmd.add_argument("--root", required=True, type=Path)
    args = cli.parse_args()
    if args.stage == "generate":
        generate(args.root, args.seed)
    else:
        fit(args.root)
