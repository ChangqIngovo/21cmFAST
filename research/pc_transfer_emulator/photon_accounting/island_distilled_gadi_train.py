"""Build the production 8L emulator from the four registered training seeds alone."""

import argparse
import json
import os
import sys
import time
from collections.abc import Iterator
from pathlib import Path

from . import island_distilled_emulator as model
from . import island_distilled_gadi as g
from . import island_spatial_gadi as spatial

Z = g.data.LATE
ANCHOR_SEEDS = spatial.FIT_SEEDS[:2]
ANCHOR_EPOCHS = (6.4, 6.3)
EXTENDED_EPOCHS = (12.0, 9.0, 7.0, *ANCHOR_EPOCHS, 6.0, 5.0, 3.0)


def _original(study: Path, seed: int, scenario: str) -> Path:
    return study / "prospective" / "original" / f"seed{seed}" / scenario


def _matched(root: Path, seed: int, arm: str) -> Path:
    return root / "prospective" / "native" / f"fid_{arm}" / f"seed{seed}" / f"z{Z:g}"


def design(
    output: Path, study: Path, archive: Path, revision: str, runtime: Path
) -> dict:
    """Select existing native and teacher inputs per case before submitting jobs."""
    labels = output / "labels" / revision
    rows, original = [], {}
    for seed in g.data.SPLITS["train"]:
        for arm in g.data.ARMS:
            dest = _matched(study, seed, arm)
            present = all(
                (dest / n).is_file()
                for n in ("match.json", "stock_receipt.json", "native.npz")
            )
            source = study if present else labels
            ref = g.data.reference_case(seed, Z, arm, 1536)
            previous = present and (archive / ref / "result.json").is_file()
            rows.append(
                {
                    "seed": seed,
                    "arm": arm,
                    "source": str(source),
                    "reference": str(archive if previous else labels),
                }
            )
            if not present:
                for sc in ("fid_flat", f"fid_{arm}"):
                    prior = _original(study, seed, sc)
                    original[f"{seed}_{sc}"] = all(
                        (prior / n).is_file()
                        for n in ("native_run.json", f"z{Z:g}.json", f"z{Z:g}.npz")
                    )
    return {
        "schema": "native-distilled-training-L256-v1",
        "revision": revision,
        "runtime": str(runtime),
        "study": str(study),
        "archive": str(archive),
        "labels": str(labels),
        "cases": rows,
        "archived_original": original,
    }


def _jobs(cfg: dict, output: Path) -> dict:
    labels, tasks = Path(cfg["labels"]), {}
    for row in cfg["cases"]:
        seed, arm = row["seed"], row["arm"]
        if row["reference"] != str(labels):
            continue
        deps = []
        if row["source"] == str(labels):
            for sc in ("fid_flat", f"fid_{arm}"):
                if not cfg["archived_original"][f"{seed}_{sc}"]:
                    name = f"standalone_native_{seed}_{sc}"
                    tasks[name] = (
                        labels / "original" / str(seed) / sc / "ready.json",
                        (),
                        ("native", seed, sc),
                    )
                    deps.append(name)
        key = g.data.reference_case(seed, Z, arm, 1536)
        tasks[f"standalone_label_{seed}_{arm}"] = (
            labels / key / "result.json",
            deps,
            ("label", row),
        )
    if cfg.get("spatial"):
        for row in cfg["cases"]:
            seed, arm = row["seed"], row["arm"]
            if seed not in spatial.FIT_SEEDS:
                continue
            label = f"standalone_label_{seed}_{arm}"
            tasks["standalone_" + spatial.job(seed, arm)] = (
                spatial.paths(output, seed, arm)[1],
                [label] if label in tasks else [],
                ("stages", row),
            )
    deps = tuple(
        k for k in tasks if k.startswith(("standalone_label_", "standalone_stages_"))
    )
    if cfg.get("continuous"):
        anchors = labels / "anchors"
        for seed in ANCHOR_SEEDS:
            for sc in ("fid_flat", *(f"fid_{a}" for a in g.data.ARMS)):
                tasks[f"standalone_series_{seed}_{sc}"] = (
                    anchors / "original" / str(seed) / sc / "ready.json",
                    (),
                    ("series", seed, sc),
                )
            for z in cfg["anchor_epochs"]:
                for arm in g.data.ARMS:
                    case = g.data.reference_case(seed, z, arm, 1536)
                    tasks[f"standalone_anchor_{case}"] = (
                        anchors / case / "result.json",
                        (
                            f"standalone_series_{seed}_fid_flat",
                            f"standalone_series_{seed}_fid_{arm}",
                        ),
                        ("anchor", seed, z, arm),
                    )
        tasks["standalone_parent"] = (
            output / "parent_ready.json",
            tuple(
                k
                for k in tasks
                if k.startswith(("standalone_label_", "standalone_anchor_"))
            ),
            ("parent",),
        )
        for name in (spatial.PRIMARY, spatial.CANDIDATE):
            tasks["standalone_" + name] = (
                output / (name + "_ready.json"),
                ("standalone_parent", *deps),
                ("trajectory", name),
            )
        deps = ("standalone_" + spatial.PRIMARY, "standalone_" + spatial.CANDIDATE)
    tasks["standalone_fit"] = (output / "trained.json", deps, ("fit",))
    return tasks


def _match(cfg: dict, seed: int, arm: str) -> None:
    study, labels = Path(cfg["study"]), Path(cfg["labels"])
    records = {}
    for sc in ("fid_flat", f"fid_{arm}"):
        if cfg["archived_original"][f"{seed}_{sc}"]:
            records[sc] = g.data.prior._parent_series(study / "prospective", sc, seed)
        else:
            folder = labels / "original" / str(seed) / sc
            ready = g.data.read_result(folder / "ready.json")
            series = json.loads((folder / "native_run.json").read_text())
            if (ready["seed"], ready["scenario"], ready["epochs"], ready["ic"]) != (
                seed,
                sc,
                [Z],
                series["initial_density_sha256"],
            ):
                raise ValueError("Training history has another IC, arm or redshift")
            records[sc] = folder, series
    if len({r[1]["initial_density_sha256"] for r in records.values()}) != 1:
        raise ValueError("Mismatched flat and slope initial conditions")
    nominal = json.loads(g.data.stock.TEMPLATE.read_text())["astro_params"]["POP2_ION"]
    g.data.native._match_epoch(
        labels / "prospective", f"fid_{arm}", seed, Z, records, nominal
    )


def _samples(cfg: dict, *, seeds=None, nominal_only=False) -> Iterator[dict]:
    for row in cfg["cases"]:
        s, a = row["seed"], row["arm"]
        if seeds is not None and s not in seeds:
            continue
        root, work = Path(row["source"]), Path(row["reference"])
        inputs, sha, ic = g.data.inputs(root, work, s, Z, a)
        if nominal_only:
            yield g._nominal(root, work, s, a, inputs, sha, ic)
        else:
            yield from g._exposures(
                root, work, s, a, inputs, sha, ic, available_only=True
            )


def _candidate_rows(cfg: dict) -> Iterator[dict]:
    """Validate both arms of each new endpoint anchor against the late training IC."""
    seeds = {}
    for row in _samples(cfg, seeds=spatial.FIT_SEEDS):
        if seeds.setdefault(row["seed"], row["ic"]) != row["ic"]:
            raise ValueError("Parent slopes do not share an initial density")
        yield row
    if set(seeds) != set(spatial.FIT_SEEDS) or len(set(seeds.values())) != len(seeds):
        raise ValueError("Incomplete or duplicated parent training ICs")
    root = Path(cfg["study"])
    anchors = Path(cfg["labels"]) / "anchors"
    epochs = tuple(cfg["anchor_epochs"])
    for seed in ANCHOR_SEEDS:
        for z in epochs:
            for arm in g.data.ARMS:
                fields, sha, ic = g.data.inputs(
                    root, anchors, seed, z, arm, training_epochs=epochs
                )
                if ic != seeds[seed]:
                    raise ValueError("Endpoint anchor has a different training IC")
                xhi, left = g.data.reference(
                    root, anchors, seed, z, arm, 1536, fields, sha, ic
                )
                yield {
                    "seed": seed,
                    "arm": arm,
                    "native_sha": sha,
                    "ic": ic,
                    "doses": 32,
                    "s": fields["s"],
                    "c": fields["c"],
                    "xhi": xhi,
                    "unabsorbed_per_H": float(
                        left / fields["c"].sum(dtype="longdouble")
                    ),
                    "redshift": z,
                    "box_len": g.data.GEOMETRY["box_len"],
                    "periods": 8,
                }


def _candidate_parent(output: Path, cfg: dict) -> None:
    """Share one CNN and one multiepoch photon inventory across both trajectories."""
    from . import island_learned_inventory as inventory

    dest = output / "emulator.json"
    if dest.exists():
        model.load(dest)
        return
    if not cfg.get("reuse_cnn"):
        g.fit(
            Path(cfg["study"]),
            Path(cfg["labels"]),
            output,
            extra=None,
            sample_factory=lambda: _candidate_rows(cfg),
            training_seeds=spatial.FIT_SEEDS,
        )
        return
    previous = model.load(Path(cfg["reuse_cnn"]))
    if (
        set(previous["field"]["training_seeds"]) != set(spatial.FIT_SEEDS)
        or previous["training"]["direction_count"] != 1536
        or previous["field_name"] != "distilled"
    ):
        raise ValueError("Reused CNN differs from the registered training split")
    records = []

    def rows():
        for row in _candidate_rows(cfg):
            keys = (
                "seed",
                "arm",
                "native_sha",
                "ic",
                "doses",
                "redshift",
                "unabsorbed_per_H",
            )
            records.append(
                {
                    **{k: row[k] for k in keys},
                    "xhi_sha256": g.data.teacher._digest(row["xhi"]),
                }
            )
            yield row

    head = inventory.fit(rows(), training_seeds=spatial.FIT_SEEDS)
    nominal = [r for r in records if r["redshift"] == Z]
    if not previous["training"]["cases"] or any(
        r not in nominal for r in previous["training"]["cases"]
    ):
        raise ValueError("Prior CNN and current training labels differ")
    training = {
        **previous["training"],
        "cases": records,
        "reused_parent_sha256": previous["sha256"],
        "redshifts": sorted({r["redshift"] for r in records}),
    }
    model.save(dest, model.package_model(previous["field"], head, training=training))


def worker(output: Path, task: str, threads: int) -> None:
    """Compute one missing training input, labelled coeval or trained checkpoint."""
    cfg = g.data.read_result(output / "campaign.json")
    stages = _jobs(cfg, output)
    receipt, _, args = stages[task]
    with g.campaign._lock(output / "locks", task):
        if receipt.exists():
            g.data.read_result(receipt)
            return
        op = args[0]
        labels = Path(cfg["labels"])
        if op == "native":
            _, seed, scenario = args
            g.data.native_series(labels, seed, scenario, training_epochs=(Z,))
        elif op == "series":
            g.data.native_series(
                labels / "anchors",
                *args[1:],
                training_epochs=tuple(cfg["anchor_epochs"]),
            )
        elif op == "anchor":
            g.data.transport(
                Path(cfg["study"]),
                labels / "anchors",
                *args[1:],
                1536,
                threads,
                training_epochs=tuple(cfg["anchor_epochs"]),
            )
        elif op == "label":
            row = args[1]
            seed, arm, root = row["seed"], row["arm"], Path(row["source"])
            if root == labels:
                _match(cfg, seed, arm)
            options = {}
            if cfg.get("spatial") and seed in spatial.FIT_SEEDS:
                options["retain_training_doses"] = tuple(
                    sorted(set(g.data.TRAINING_DOSES) | set(spatial.STAGES[:-1]))
                )
            g.data.transport(root, labels, seed, Z, arm, 1536, threads, **options)
        elif op == "stages":
            row = args[1]
            spatial.acquire(
                output,
                Path(row["source"]),
                Path(row["reference"]),
                row["seed"],
                row["arm"],
                threads,
                **(
                    {"reuse": Path(cfg["reuse_stages"])}
                    if cfg.get("reuse_stages")
                    else {}
                ),
            )
        elif op in ("parent", "trajectory"):
            if op == "parent":
                _candidate_parent(output, cfg)
                name = "emulator"
            else:
                name = args[1]
                spatial.fit(
                    output,
                    lambda: _samples(
                        cfg, seeds=spatial.SPECTRAL_SEEDS, nominal_only=True
                    ),
                    continuous=name == spatial.CANDIDATE,
                )
            checkpoint = output / (name + ".json")
            trained, _ = spatial.dispatch(checkpoint)
            g._save(
                receipt,
                g.data.signed({"model": str(checkpoint), "sha256": trained["sha256"]}),
            )
        else:
            dest = output / "emulator.json"
            if cfg.get("continuous"):
                for key in ("standalone_parent", *stages[task][1]):
                    ready = g.data.read_result(stages[key][0])
                    if (
                        spatial.dispatch(Path(ready["model"]))[0]["sha256"]
                        != ready["sha256"]
                    ):
                        raise ValueError("Spatial weights changed before verification")
            elif not dest.is_file():
                g.fit(
                    Path(cfg["study"]),
                    labels,
                    output,
                    extra=None,
                    sample_factory=lambda: (
                        _samples(cfg, seeds=spatial.FIT_SEEDS)
                        if cfg.get("spatial")
                        else _samples(cfg)
                    ),
                    training_seeds=spatial.FIT_SEEDS if cfg.get("spatial") else None,
                )
            runtime = model
            trained = model.load(dest)
            if cfg.get("continuous"):
                dest = output / (spatial.CANDIDATE + ".json")
                trained = spatial.module(spatial.CANDIDATE).load(dest)
                runtime = spatial
            elif cfg.get("spatial"):
                spatial.fit(
                    output,
                    lambda: _samples(
                        cfg, seeds=spatial.SPECTRAL_SEEDS, nominal_only=True
                    ),
                )
                dest = output / (spatial.PRIMARY + ".json")
                trained = spatial.module(spatial.PRIMARY).load(dest)
                runtime = spatial
            first = cfg["cases"][0]
            native = (
                _matched(Path(first["source"]), first["seed"], first["arm"])
                / "native.npz"
            )
            example = output / "example_xHI.npz"
            runtime.main(
                [
                    "--model",
                    str(dest),
                    "--input",
                    str(native),
                    "--output",
                    str(example),
                    "--redshift",
                    str(Z),
                    "--box-len",
                    "256",
                    "--periods",
                    "8",
                ]
            )
            g._save(
                receipt,
                g.data.signed(
                    {
                        "model": str(dest),
                        "sha256": trained["sha256"],
                        "example_input": str(native),
                        "example_output": str(example),
                        "redshift": Z,
                        "box_len": 256,
                        "periods": 8,
                        "purpose": "training-input inference example",
                    }
                ),
            )


def _done(output: Path) -> bool:
    path = output / "trained.json"
    if not path.is_file():
        return False
    trained = g.data.read_result(path)
    if (
        spatial.dispatch(Path(trained["model"]))[0]["sha256"] != trained["sha256"]
        or not Path(trained["example_output"]).is_file()
    ):
        raise ValueError("Trained model or example output missing or inconsistent")
    return True


def _external_dependencies(cfg, archive):
    """Recover pending V3 jobs when requesting an existing full fit on its own."""
    # A train-only resubmission may reconnect to a full DAG while its
    # external V3 label jobs are still in the queue.
    shared_reference_jobs = {}
    for row in cfg["cases"]:
        if Path(row["reference"]) != archive:
            continue
        pair = row["seed"], row["arm"]
        name = g.data.reference_case(pair[0], Z, pair[1], 1536)
        shared_reference_jobs[pair] = []
        if (archive / name / "result.json").is_file():
            continue
        registry = archive / "jobs.json"
        attempts = (
            g.campaign._read(registry).get(name, []) if registry.is_file() else []
        )
        job = g.campaign.current_job(attempts[-1]) if attempts else None
        if not job:
            if (archive / name / "result.json").is_file():
                continue
            raise FileNotFoundError(
                f"Shared reference {name} is missing. Resume with spatial-submit."
            )
        shared_reference_jobs[pair] = [job]
    return shared_reference_jobs


def _register_anchors(cfg):
    extended = os.getenv("PC_SPATIAL_EXTRA_EPOCHS", "0")
    if extended not in ("0", "1"):
        raise ValueError("Set PC_SPATIAL_EXTRA_EPOCHS to 0 or 1")
    epochs = (
        EXTENDED_EPOCHS
        if extended == "1" and not cfg.get("reuse_cnn")
        else ANCHOR_EPOCHS
    )
    cfg.update(continuous=True, anchor_epochs=list(epochs))
    sys.stdout.write(
        f"Paired training uses {len(ANCHOR_SEEDS)} seeds for {len(epochs)} extra epochs, "
        f"{len(ANCHOR_SEEDS) * len(g.data.ARMS) * len(epochs)} anchor labels. "
        f"Reusing prior CNN: {bool(cfg.get('reuse_cnn'))}.\n"
    )


def _reuse_training(cfg, reuse_train, continuous):
    """Pin compatible prior native sources and weights without modifying their owner."""
    prev = g.data.read_result(reuse_train / "campaign.json")
    if (prev["study"], prev["archive"], prev["runtime"]) != (
        cfg["study"],
        cfg["archive"],
        cfg["runtime"],
    ):
        raise ValueError(
            "Older training receipts use different native inputs or runtime"
        )
    if continuous and prev.get("spatial"):
        cfg["reuse_stages"] = str(reuse_train)
        if (reuse_train / "emulator.json").is_file():
            cfg["reuse_cnn"] = str(reuse_train / "emulator.json")
    existing = {(r["seed"], r["arm"]): r for r in prev["cases"]}
    for i, row in enumerate(cfg["cases"]):
        key = row["seed"], row["arm"]
        if key in existing:
            old = existing[key]
            receipt = (
                Path(old["reference"])
                / g.data.reference_case(key[0], Z, key[1], 1536)
                / "result.json"
            )
            if (
                receipt.is_file()
                and (_matched(Path(old["source"]), *key) / "native.npz").is_file()
            ):
                cfg["cases"][i] = old


def submit(
    output: Path,
    study: Path,
    archive: Path,
    revision: str,
    runtime: Path,
    *,
    upgraded: bool = False,
    continuous: bool = False,
    reuse_train: Path | None = None,
    shared_reference_jobs: dict[tuple[int, str], list[str]] | None = None,
) -> str | None:
    """Attach the fit to missing training-only PBS jobs, resuming the pinned plan."""
    if continuous and (not upgraded or g.recovery.CURRENT.get() is None):
        raise ValueError("Paired training requires the bounded spatial controller")
    with g.campaign._lock(output, "submit"):
        meta = output / "campaign.json"
        if not meta.exists():
            cfg = design(output, study, archive, revision, runtime)
            if upgraded:
                cfg["spatial"] = True
                if shared_reference_jobs is not None:
                    # Original and V3 workers registered by this submission produce these exact inputs.
                    for row in cfg["cases"]:
                        row.update(source=str(study), reference=str(archive))
                if reuse_train and (reuse_train / "campaign.json").is_file():
                    _reuse_training(cfg, reuse_train, continuous)
            if continuous:
                _register_anchors(cfg)
            g._save(meta, g.data.signed(cfg))
        cfg = g.data.read_result(meta)
        if (cfg["study"], cfg["archive"], cfg["revision"], cfg["runtime"]) != (
            str(study),
            str(archive),
            revision,
            str(runtime),
        ):
            raise ValueError(
                "Existing emulator training directory belongs to different source archives"
            )
        if (
            bool(cfg.get("spatial")) != upgraded
            or bool(cfg.get("continuous")) != continuous
        ):
            raise ValueError(
                "Training output already belongs to a different forecast family"
            )
        if (output / "trained.json").is_file():
            receipt = g.data.read_result(output / "trained.json")
            if (
                Path(receipt["model"]).is_file()
                and Path(receipt["example_output"]).is_file()
            ):
                return None
            raise FileNotFoundError(
                f"Incomplete model or example for {output / 'trained.json'}"
            )
        if shared_reference_jobs is None:
            shared_reference_jobs = _external_dependencies(cfg, archive)
        repo = Path(__file__).resolve().parents[3]
        ids = {}
        for task, (receipt, deps, operation) in _jobs(cfg, output).items():
            if receipt.exists():
                g.data.read_result(receipt)
                continue
            env = {
                "PC_DISTILLED_TASK": task,
                "PC_DISTILLED_OUTPUT": str(output),
                "PC_DISTILLED_RUNTIME": str(runtime),
                "PC_DISTILLED_REVISION": revision,
            }
            shared = []
            if shared_reference_jobs is not None:
                # Early exposure replays consume only their own nominal reference.
                rows = (
                    cfg["cases"]
                    if operation[0] in ("fit", "parent")
                    else ([operation[1]] if operation[0] == "stages" else [])
                )
                shared = sorted(
                    {
                        job
                        for row in rows
                        if Path(row["reference"]) == archive
                        for job in shared_reference_jobs[(row["seed"], row["arm"])]
                    }
                )
            ids[task] = g.campaign._launch(
                repo,
                revision,
                output,
                task,
                g.WORKER,
                env,
                [*shared, *(ids.get(d) for d in deps)],
                check_dependencies=True,
                **(
                    {"resources": "ncpus=1,mem=32GB,jobfs=8GB,walltime=24:00:00"}
                    if operation[0] in ("fit", "parent", "trajectory", "series", "native")
                    else {}
                ),
            )
        return ids.get("standalone_fit")


def monitor(output: Path, *, wait: bool) -> None:
    """Report training progress and print direct inference inputs when complete."""
    if not (output / "campaign.json").is_file():
        sys.stdout.write(
            f"Training has not started. Model location: {output / 'emulator.json'}\n"
        )
        return
    cfg = g.data.read_result(output / "campaign.json")
    jobs = _jobs(cfg, output)
    selected = output / (
        spatial.PRIMARY + ".json" if cfg.get("spatial") else "emulator.json"
    )
    while not _done(output):
        needed = {k for k, (p, _, _) in jobs.items() if not p.is_file()}
        sys.stdout.write(
            f"Remaining training tasks: {len(needed)}. Model: {selected}\n"
        )
        sys.stdout.flush()
        if not wait:
            return
        missing = [(output / "successor_jobs.json", t) for t in sorted(needed)]
        failure = g.campaign._terminal(missing)
        if failure and not jobs[failure[0][1]][0].is_file():
            raise SystemExit(failure[1])
        if needed:
            time.sleep(60)
    result = g.data.read_result(output / "trained.json")
    sys.stdout.write(
        f"Trained model: {result['model']}\nNative example: {result['example_input']}\nPredicted xHI: {result['example_output']}\n"
    )


def main() -> None:
    """Submit missing training work or inspect an already trained model."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("train", "train-status"))
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--study", required=True, type=Path)
    cli.add_argument("--archive", required=True, type=Path)
    cli.add_argument("--runtime", required=True, type=Path)
    cli.add_argument("--revision", required=True)
    cli.add_argument("--spatial", action="store_true")
    cli.add_argument("--reuse-train", type=Path)
    a = cli.parse_args()
    output = a.output.resolve()
    if a.action == "train":
        submit(
            output,
            a.study.resolve(),
            a.archive.resolve(),
            a.revision,
            a.runtime.resolve(),
            upgraded=a.spatial,
            reuse_train=a.reuse_train,
        )
    monitor(output, wait=a.action == "train")


if __name__ == "__main__":
    main()
