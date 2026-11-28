"""Prepare paired late fields and freeze two specified native-only emulator families."""
import argparse
from contextlib import contextmanager
import fcntl
import json
import os
from pathlib import Path
import sys

CAMPAIGN = Path(__file__).resolve().parents[1]
PACKAGE = CAMPAIGN.parent
sys.path.insert(0, str(CAMPAIGN))
import campaign as archive

TRAIN = (77011, 77012, 77013)
SPATIAL_TRAIN = (77011, 77012)
VALIDATION = 77021
REGRESSION = 95417
EPOCHS = (7.0, 6.5, 6.25, 6.0)
MODELS = ("wavelet_mlp", "scattering_mlp")
FIELD_KEYS = ("native", "pc_teacher", "emulator")


def use_checkout():
    """Augment the prepared physics package with the checked-out emulator modules."""
    import research.pc_analytic_emulator as package

    # Load the checkout before the older package in the prepared runtime.
    # Convert namespace paths to a list so this also works with PEP 420 packages.
    package.__path__ = [str(PACKAGE), *(entry for entry in package.__path__ if str(entry) != str(PACKAGE))]


@contextmanager
def locked(path):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def records(root, seed):
    """Validate the complete coeval series and return rows compatible with ref.labeled."""
    if seed == REGRESSION:
        directory = Path(os.environ["PC_LATE_REGRESSION"]).resolve()
        split, expected = "regression", archive.COARSE
    elif seed in (*TRAIN, VALIDATION):
        directory = Path(root).resolve() / f"seed{seed}"
        split = "train" if seed in TRAIN else "validation"
        expected = list(EPOCHS)
    else:
        raise ValueError(f"Seed {seed} is outside the verification design")
    rows = list(archive.indexed_records(directory, split, seed, expected))
    for row in rows:
        for name in FIELD_KEYS:
            row[name] = Path(row[name])
    return sorted(rows, key=lambda row: -row["redshift"])


def generate(root, seed):
    if seed not in (*TRAIN, VALIDATION):
        raise ValueError("Only generate prespecified development fields")
    from series_teacher import generate as generate_coeval
    from run_series import run_epoch

    root = Path(root).resolve()
    out = root / f"seed{seed}"
    with locked(out / "field_generation.lock"):
        if (out / "completed.json").is_file():
            records(root, seed)
            return
        checkpoint = out / "native_and_teacher.json"
        if checkpoint.is_file():
            rows = archive.read(checkpoint)
        else:
            # The installed generator resumes each verified native and PC checkpoint.
            generated = generate_coeval(Path(os.environ["PC_LATE_PARENT"]).resolve(),
                        out / "simulation", seeds=[seed], redshifts=list(EPOCHS),
                        dimension=128, highres_dimension=384, threads=32)
            rows = sorted(generated, key=lambda row: -row["redshift"])
            # Persist canonical paths if an installed release returns pathlib objects.
            rows = json.loads(json.dumps(rows, default=os.fspath))
        initials = {row["initial_conditions_sha256"] for row in rows}
        if ([row["redshift"] for row in rows] != list(EPOCHS) or len(initials) != 1
                or any((row["seed"], row["dimension"], row["highres_dimension"], row["box_len"])
                       != (seed, 128, 384, 256.) for row in rows)):
            raise ValueError(f"Incomplete or unpaired native/teacher snapshots for {seed}")
        archive.freeze(checkpoint, rows)
        index = []
        for row in rows:
            z = row["redshift"]
            epoch = out / "epochs" / f"z{z:g}"
            epoch.mkdir(parents=True, exist_ok=True)
            checkpoint = epoch / "index.json"
            if checkpoint.exists():
                item = archive.read(checkpoint)
            else:
                # run_epoch reuses atomically published v2 fields after an interruption.
                item = run_epoch(row, epoch, Path(os.environ["PC_LATE_V2"]).resolve(), seed, z, 128)
                item = json.loads(json.dumps(item, default=os.fspath))
            if (item["seed"], item["redshift"]) != (seed, z):
                raise ValueError(f"Wrong existing record for seed {seed} at z={z}")
            archive.freeze(checkpoint, item)
            index.append(item)
            print(f"Paired native, teacher and v2 fields ready for seed {seed} z={z:g}", flush=True)
        archive.freeze(out / "epoch_index.json", index)
        archive.freeze(out / "completed.json", dict(complete=True, seed=seed, output_HII_DIM=128,
                       initial_conditions_sha256=initials.pop(), epoch_index_sha256=archive.digest(out/"epoch_index.json")))
        records(root, seed)


def frozen(root):
    """Verify the published weights, training manifest and serving implementation."""
    use_checkout()
    from research.pc_analytic_emulator.sweep_models import inference

    folder = Path(root).resolve() / "models"
    seal = archive.read(folder / "freeze.json")
    paths = {name: folder / (name + ".json") for name in MODELS}
    if (seal["model_sha256"] != {name: archive.digest(path) for name, path in paths.items()}
            or seal["training_manifest_sha256"] != archive.digest(folder / "training_manifest.json")
            or seal["preparation_code_sha256"] != archive.digest(__file__)):
        raise ValueError("Verification weights, training manifest or code changed after fitting")
    for name, path in paths.items():
        model = inference.load(path)
        if (model["name"] != name or model["manifest_sha256"] != seal["training_manifest_sha256"]
                or model["training_seeds"] != list(TRAIN) or model["spatial_training_seeds"] != list(SPATIAL_TRAIN)):
            raise ValueError(f"Incorrect frozen {name} model identity")
    return paths


def fit(root):
    use_checkout()
    import numpy as np
    from research.pc_analytic_emulator import late_candidate as ref
    from research.pc_analytic_emulator.sweep_models import inference, search

    root = Path(root).resolve()
    folder = root / "models"
    with locked(folder / "fit.lock"):
        # Enumerate only training seeds, before any validation or regression labels.
        rows = [row for seed in TRAIN for row in records(root, seed)]
        initials = {str(row["seed"]): row["initial_conditions_sha256"] for row in rows}
        if len(set(initials.values())) != len(TRAIN):
            raise ValueError("Training realizations share native initial conditions")
        manifest = folder / "training_manifest.json"
        specs = [{**row, **{k: str(row[k]) for k in FIELD_KEYS}} for row in rows]
        archive.freeze(manifest, dict(box_len=256., dimension=128, records=specs))
        if (folder / "freeze.json").exists():
            return frozen(root)
        _, rows, design = ref.manifest_rows(manifest)
        identity = None
        training = []
        spatial = []

        def samples():
            nonlocal identity
            for row in rows:
                seed, z = row["seed"], row["redshift"]
                build, inputs, base, truth = ref.labeled(row, 128, 256.)
                if identity is not None and build != identity:
                    raise ValueError("Training snapshots mix native or v2 implementations")
                identity = build
                s, c, es = (inputs[k] for k in ("source", "capacity", "native_es_xHI"))
                features = ref.budget_features(s, c, es, base["xHI"])
                training.append(dict(seed=seed, redshift=z, teacher_fully_ionized=not bool(np.any(truth)),
                                     native_photon_floor=float(features[2]),
                                     teacher_xHI_mass=float(np.average(truth, weights=c))))
                if seed in SPATIAL_TRAIN and z == 6.5:
                    if not np.any(truth):
                        raise ValueError(f"Spatial training seed {seed} is already exhausted")
                    spatial.append((s, c, es, base["xHI"], truth, z, 256.))
                yield inputs, base, truth, seed, z

        heads = ref.fit_heads(samples(), 256.)
        # This experiment isolates late spatial corrections. Keep the mid-stage
        # first-shell transfer at zero outside the frozen v2 late mixture.
        heads["first_shell_gains"] = [0.] * len(heads["first_shell_gains"])
        incumbent = dict(schema=ref.SCHEMA, implementation=ref.code_version(), dimension=128, box_len=256.,
                         identity=identity, design_sha256=design, manifest_sha256=ref.sha(manifest),
                         training_seeds=list(TRAIN), training_snapshots=len(rows), **heads)
        if len(spatial) != len(SPATIAL_TRAIN):
            raise ValueError("Missing prescribed spatial training redshift or seed")
        inv = inference.fit_inventory(spatial)
        paths = {}
        for name in MODELS:
            component = dict(name=name, parameters=inference.registry()[name].fit(iter(spatial), name))
            model = search.artifact(incumbent, [component], name, inv)
            model.update(spatial_training_seeds=list(SPATIAL_TRAIN), spatial_training_redshifts=[6.5],
                         inventory_training_seeds=list(SPATIAL_TRAIN), late_budget_training_redshifts=list(EPOCHS))
            path = folder / (name + ".json")
            ref.write_json(path, model, immutable=True)
            paths[name] = path
            print(f"Fitted {name} using training fields only", flush=True)
        seal = dict(schema="late-verification-fit-v1", preparation_code_sha256=ref.sha(__file__),
                    training_manifest_sha256=ref.sha(manifest), model_sha256={n: ref.sha(p) for n,p in paths.items()},
                    training_initial_conditions_sha256=initials, implementation=inference.version(),
                    endpoint_gate_active=heads["budget"]["endpoint"] is not None,
                    endpoint_classifier=heads["budget"]["endpoint"], training_labels=training,
                    fitted_inventory_examples=len(inv["coordinates"]),
                    spatial_redshift=6.5, spatial_seeds=list(SPATIAL_TRAIN), budget_seeds=list(TRAIN),
                    budget_redshifts=list(EPOCHS), selection_used_validation=False, mid_first_shell_gains_disabled=True)
        ref.write_json(folder / "freeze.json", seal, immutable=True)
        return frozen(root)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    tasks = parser.add_subparsers(dest="stage", required=True)
    gen = tasks.add_parser("generate")
    gen.add_argument("--root", type=Path, required=True)
    gen.add_argument("--seed", type=int, required=True)
    train = tasks.add_parser("fit")
    train.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    if args.stage == "generate":
        generate(args.root, args.seed)
    else:
        fit(args.root)
