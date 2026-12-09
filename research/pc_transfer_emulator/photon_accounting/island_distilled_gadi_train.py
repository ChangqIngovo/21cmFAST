"""Build the production 8L emulator from the four registered training seeds alone."""

import argparse
import json
import sys
import time
from collections.abc import Iterator
from pathlib import Path

from . import island_distilled_emulator as model
from . import island_distilled_gadi as g
from . import island_spatial_gadi as spatial

Z = g.data.LATE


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
    tasks["standalone_fit"] = (
        output / "trained.json",
        tuple(
            k
            for k in tasks
            if k.startswith(("standalone_label_", "standalone_stages_"))
        ),
        ("fit",),
    )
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
            )
        else:
            dest = output / "emulator.json"
            if not dest.is_file():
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
            if cfg.get("spatial"):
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


def submit(
    output: Path,
    study: Path,
    archive: Path,
    revision: str,
    runtime: Path,
    *,
    upgraded: bool = False,
    reuse_train: Path | None = None,
    shared_reference_jobs: dict[tuple[int, str], list[str]] | None = None,
) -> str | None:
    """Attach the fit to missing training-only PBS jobs, resuming the pinned plan."""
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
                    prev = g.data.read_result(reuse_train / "campaign.json")
                    if (prev["study"], prev["archive"], prev["runtime"]) != (
                        str(study),
                        str(archive),
                        str(runtime),
                    ):
                        raise ValueError(
                            "Older training receipts use different native inputs or runtime"
                        )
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
                                and (
                                    _matched(Path(old["source"]), *key) / "native.npz"
                                ).is_file()
                            ):
                                cfg["cases"][i] = old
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
        if bool(cfg.get("spatial")) != upgraded:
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
                    if operation[0] == "fit"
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
                    if task == "standalone_fit"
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
