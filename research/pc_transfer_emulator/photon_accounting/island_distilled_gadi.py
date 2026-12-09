"""Fit a native-input emulator and compare it to the frozen front on the L256 archive."""

import argparse
import json
import sys
import time
from collections.abc import Callable, Iterator
from functools import partial
from pathlib import Path
from statistics import median

import numpy as np

from research.pc_transfer_emulator.gadi_campaign.submit import _save

from . import island_front_compare as paired
from . import island_front_path_model as front
from . import island_history_steps as history
from . import island_path_forecast as legacy
from . import island_pbs_recovery as recovery
from . import island_sparse_gadi as archived
from . import island_spatial_gadi as spatial
from . import island_successor_gadi as campaign
from . import island_successor_gadi_score as paths
from . import island_v3_gadi_data as data
from . import island_v3_study as scoring
from .island_path_forecast_score import _contrast

WORKER = "research/pc_transfer_emulator/photon_accounting/island_distilled_gadi.pbs"
FACTORS = (0.999, 0.99999, 1.0, 1.00001, 1.001)
REFERENCE = "b18004fcb766cd8507c2e463616b3c2ba0333f3f"
PARENT = "7b3a1233e1df070a58307b20e15219085f856b4d"
METHODS = ("front", "distilled")
TRAIN_EPOCHS = (12.0, 9.0, 7.0, 6.0, 5.0)
TRAIN_SEED = data.SPLITS["train"][0]
Case = tuple[str, int, str, float, int]


def cases(full: bool = True) -> Iterator[Case]:
    """Yield the preregistered independent seeds, epochs, paths and slope arms."""
    for cohort, seed, arm, z in campaign._cases():
        if cohort != "historical" and (full or cohort != "history"):
            yield cohort, seed, arm, z, 8
    if not full:
        return
    for periods in (8, *paths.LONG):
        for arm in data.ARMS:
            yield "historical", 107097, arm, data.LATE, periods


def case_id(case: Case) -> str:
    """Identify a single scored field."""
    cohort, seed, arm, z, periods = case
    return f"{cohort}_{seed}_{arm}_z{z:g}_p{periods}"


def task_id(case: Case) -> str:
    """Group four adjacent coevals per history worker."""
    cohort, seed, arm, z, _ = case
    if cohort == "history":
        return f"{cohort}_{seed}_{arm}_{data.EPOCHS.index(z) // 4}"
    return case_id(case)


def _exposures(
    study: Path,
    work: Path,
    seed: int,
    arm: str,
    fields: dict,
    sha: str,
    ic: str,
    *,
    available_only: bool = False,
) -> Iterator[dict]:
    """Read one authenticated reference and its training-only prefix checkpoints."""
    source, capacity = fields["s"], fields["c"]
    fine, left = data.reference(
        study, work, seed, data.LATE, arm, 1536, fields, sha, ic
    )
    atoms = float(capacity.sum(dtype=np.longdouble))
    prefix_args = {"available_only": True} if available_only else {}
    exposures = data.training_prefixes(
        work, seed, arm, source, capacity, sha, ic, **prefix_args
    )
    for doses, target, reserve in [*exposures, (32, fine, left / atoms)]:
        yield {
            "seed": seed,
            "arm": arm,
            "native_sha": sha,
            "ic": ic,
            "doses": doses,
            "s": source if doses == 32 else source * (doses / 32),
            "c": capacity,
            "xhi": target,
            "unabsorbed_per_H": reserve,
            "redshift": data.LATE,
            "box_len": 256.0,
            "periods": 8,
        }


def _nominal(study, work, seed, arm, fields, sha, ic):
    fine, reserve = data.reference(
        study, work, seed, data.LATE, arm, 1536, fields, sha, ic
    )
    c = fields["c"]
    return {
        "seed": seed,
        "arm": arm,
        "native_sha": sha,
        "ic": ic,
        "doses": 32,
        "s": fields["s"],
        "c": c,
        "xhi": fine,
        "unabsorbed_per_H": float(reserve / c.sum(dtype=np.longdouble)),
        "redshift": data.LATE,
        "box_len": 256.0,
        "periods": 8,
    }


def training(study: Path, work: Path, extra: Path | None = None) -> Iterator[dict]:
    """Read only predeclared training seeds and their signed nominal and partial exposures."""
    for seed in data.SPLITS["train"]:
        for arm in data.ARMS:
            fields, sha, ic = data.inputs(study, work, seed, data.LATE, arm)
            yield from _exposures(study, work, seed, arm, fields, sha, ic)

    if extra is not None:
        for arm in data.ARMS:
            _, _, original_ic = data.inputs(study, work, TRAIN_SEED, data.LATE, arm)
            for z in TRAIN_EPOCHS:
                fields, sha, ic = data.inputs(
                    study, extra, TRAIN_SEED, z, arm, training_epochs=TRAIN_EPOCHS
                )
                if ic != original_ic:
                    raise ValueError(
                        "Multiepoch training field does not match the archived training seed"
                    )
                xhi, left = data.reference(
                    study, extra, TRAIN_SEED, z, arm, 1536, fields, sha, ic
                )
                c = fields["c"]
                yield {
                    "seed": TRAIN_SEED,
                    "arm": arm,
                    "native_sha": sha,
                    "ic": ic,
                    "doses": 32,
                    "s": fields["s"],
                    "c": c,
                    "xhi": xhi,
                    "unabsorbed_per_H": float(left / c.sum(dtype=np.longdouble)),
                    "redshift": z,
                    "box_len": 256.0,
                    "periods": 8,
                }


def _training_jobs(output: Path) -> dict:
    """Map native/transport job names to receipts and dependencies for the training-only seed."""
    tasks = {}
    for sc in ("fid_flat", *(f"fid_{a}" for a in data.ARMS)):
        name = "training_native_" + sc
        tasks[name] = (
            output / "original" / str(TRAIN_SEED) / sc / "ready.json",
            (),
            (sc,),
        )
    for z in TRAIN_EPOCHS:
        for arm in data.ARMS:
            label = data.reference_case(TRAIN_SEED, z, arm, 1536)
            tasks["training_" + label] = (
                output / label / "result.json",
                ("training_native_fid_flat", "training_native_fid_" + arm),
                (z, arm),
            )
    return tasks


def fit(
    study: Path,
    work: Path,
    output: Path,
    *,
    extra: Path | None,
    sample_factory: Callable | None = None,
    training_seeds: tuple | None = None,
) -> None:
    """Fit two native-input predictors on registered coevals and publish one checkpoint."""
    from . import island_distilled_emulator as emulator
    from . import island_distilled_field, island_learned_inventory

    records = []
    samples = sample_factory or partial(training, study, work, extra)

    def field_rows():
        for row in samples():
            record = {
                k: row[k]
                for k in ("seed", "arm", "native_sha", "ic", "doses", "redshift")
            }
            records.append(
                {
                    **record,
                    "xhi_sha256": data.teacher._digest(row["xhi"]),
                    "unabsorbed_per_H": row["unabsorbed_per_H"],
                }
            )
            yield tuple(
                row[k]
                for k in ("seed", "s", "c", "xhi", "redshift", "box_len", "periods")
            )

    seeds = data.SPLITS["train"] if training_seeds is None else training_seeds
    field_model = island_distilled_field.fit(field_rows(), training_seeds=seeds)
    inventory_model = island_learned_inventory.fit(samples(), training_seeds=seeds)
    trained = emulator.package_model(
        field_model,
        inventory_model,
        training={
            "cases": records,
            "direction_count": 1536,
            "seeds": list(seeds),
            "redshifts": sorted({r["redshift"] for r in records}),
        },
    )
    emulator.save(output / "emulator.json", trained)


def _config(output: Path) -> tuple[dict, list[Path]]:
    cfg = data.read_result(output / "campaign.json")
    return cfg, [Path(cfg[k]) for k in ("study", "work", "previous", "fine", "coarse")]


def inputs_for(
    case: Case, study: Path, work: Path, fine_root: Path, coarse_root: Path
) -> tuple:
    """Read matching native inputs, 384/1536 references and historical island coordinates."""
    cohort, seed, arm, z, periods = case
    if cohort != "historical":
        s, c, fine, coarse, remaining, coords, _, ident = paired._gadi_case(
            study, work, seed, arm, z
        )
        if fine is None or coarse is None:
            raise FileNotFoundError(
                f"Paired 384/1536 references missing for {case_id(case)}"
            )
        return s, c, fine, coarse, remaining, coords, ident
    if periods == 8:
        s, c, _, coarse, fine, ledger, coords = archived._references(
            study, fine_root, arm
        )
    else:
        s, c, _ = paths.path._inputs("historical", study, arm, need_baseline=False)
        fine, ledger, _ = paths._read_ref(fine_root, arm, periods, 1536, s, c)
        coarse, _, _ = paths._read_ref(coarse_root, arm, periods, 384, s, c)
        coords = paths._focus(study, arm)
    return s, c, fine, coarse, ledger["escaped"] + ledger["pending"], coords, {}


def score_case(case: Case, predictors: dict[str, Callable], inputs: tuple) -> dict:
    """Measure two warm predictions per method and evaluate all registered field gates."""
    _, _, _, z, _ = case
    s, c, fine, coarse, reserve, coords, ident = inputs
    nominals, metrics = {}, {}
    for predict in predictors.values():
        # Warm up compilation and feature caches outside the paired timings.
        predict(s, c)
    walls = {name: [] for name in predictors}
    for order in (tuple(predictors), tuple(reversed(predictors))):
        for name in order:
            start = time.perf_counter()
            x, audit = predictors[name](s, c)
            walls[name].append(time.perf_counter() - start)
            if name in nominals and not np.allclose(
                x, nominals[name][0], atol=1e-12, rtol=0
            ):
                raise ArithmeticError("Repeated inference changed the prediction")
            nominals[name] = x, audit
    for name, predict in predictors.items():
        x, audit = nominals[name]
        d = scoring.assess(x, fine, coarse, s, c, z, 256.0, audit, reserve)
        varied = [x if f == 1 else predict(f * s, c)[0] for f in FACTORS]
        metrics[name] = {
            **d,
            "response": scoring.response_metrics(varied),
            "wall_seconds": walls[name],
            "median_wall_seconds": median(walls[name]),
            "prediction_sha256": data.teacher._digest(x),
        }
    return {
        "case": list(case),
        "sources": {
            **ident,
            **{
                k: data.teacher._digest(v)
                for k, v in (
                    ("source", s),
                    ("capacity", c),
                    ("reference_1536", fine),
                    ("reference_384", coarse),
                )
            },
        },
        "methods": metrics,
        "source_multipliers": FACTORS,
        "regions": paired._focus(
            coords,
            {"d1536": fine, "d384": coarse, **{n: a[0] for n, a in nominals.items()}},
        ),
    }


def _receipt(output: Path, case: Case, identity: dict | None) -> dict | None:
    path = output / "scores" / (case_id(case) + ".json")
    if not path.exists():
        return None
    result = data.read_result(path)
    if result.get("case") != list(case) or result.get("identity") != identity:
        raise ValueError(f"Score belongs to another case or model at {path}")
    return result


def _models(previous: Path, work: Path, output: Path) -> tuple[dict, dict, dict]:
    from . import island_distilled_emulator as emulator

    base = legacy.load_bundle(work / "selection.json", candidate="monotone_surrogate")
    prior = front.attach(base, previous / "front.json")
    student = emulator.load(output / "emulator.json")
    identity = {
        "front": prior["model_sha256"],
        "distilled": data.teacher._checksum(student),
    }
    if data.read_result(output / "campaign.json").get("spatial"):
        for name in spatial.MODELS:
            m = spatial.module(name).load(output / (name + ".json"))
            if m["parent"]["sha256"] != student["sha256"]:
                raise ValueError("Spatial fit differs from parent CNN")
            identity[name] = m["sha256"]
    return student, prior, identity


def _adopted_identity(output: Path, cfg: dict) -> dict | None:
    path = output / "adopted.json"
    if not path.is_file():
        return None
    receipt = data.read_result(path)
    if receipt["campaign_checksum"] != data.teacher._checksum(cfg):
        raise ValueError("Adopted weights belong to a different validation campaign")
    return receipt["model_identity"]


def _adopt_validation_models(output: Path, cfg: dict) -> None:
    """Authenticate completed inputs and publish the model identities for all workers."""
    previous, work = Path(cfg["previous"]), Path(cfg["work"])
    upstream = json.loads((previous / "campaign.json").read_text())
    if (
        previous.name != REFERENCE
        or upstream["revision"] != REFERENCE
        or work.name != PARENT
        or any(
            Path(upstream[k]).resolve() != Path(cfg[k]).resolve()
            for k in ("study", "work", "fine", "coarse")
        )
    ):
        raise ValueError("Pinned reference campaign differs from the validation inputs")
    study = Path(cfg["study"])
    runtime = json.loads((study / "campaign.json").read_text())["parent"]
    if Path(runtime).resolve() != Path(cfg["runtime"]).resolve():
        raise ValueError("Reference campaign uses a different native runtime")
    spatial.adopt(output, Path(cfg["trained"]), revision=cfg["revision"])
    _, _, identity = _models(previous, work, output)
    campaign._pin(
        output / "adopted.json",
        data.signed(
            {
                "campaign_checksum": data.teacher._checksum(cfg),
                "model_identity": identity,
            }
        ),
    )


def _worker(output: Path, task: str, threads: int):
    from . import island_distilled_emulator as emulator

    if task.startswith("standalone_"):
        from . import island_distilled_gadi_train as standalone

        return standalone.worker(output, task, threads)
    if task == "predict":
        from .island_forecast_pbs import worker

        return worker(output)
    if task == "reference_manifest":
        from .island_reference_pbs import prepare_front

        return prepare_front(output)
    cfg, (study, work, previous, fine, coarse) = _config(output)
    with campaign._lock(output / "locks", task):
        if task == "adopt":
            return _adopt_validation_models(output, cfg)
        if cfg["multi_epoch"] and task.startswith("training_"):
            receipt, _, args = _training_jobs(output)[task]
            if receipt.exists():
                data.read_result(receipt)
            elif len(args) == 1:
                data.native_series(
                    output, TRAIN_SEED, *args, training_epochs=TRAIN_EPOCHS
                )
            else:
                z, arm = args
                data.transport(
                    study,
                    output,
                    TRAIN_SEED,
                    z,
                    arm,
                    1536,
                    threads,
                    training_epochs=TRAIN_EPOCHS,
                )
            return
        if task == "fit":
            if not (output / "emulator.json").exists():
                fit(study, work, output, extra=output if cfg["multi_epoch"] else None)
            emulator.load(output / "emulator.json")
            return
        adopted = _adopted_identity(output, cfg)
        if task == "report" and adopted is not None:
            result = report(output, adopted, write=False)
            if not result["complete"]:
                raise RuntimeError(
                    "PBS score jobs finished with missing validation cases"
                )
            _save(output / "summary.json", data.signed(result))
            return result
        student, prior, identity = _models(previous, work, output)
        if adopted is not None and identity != adopted:
            raise ValueError("Validation weights changed after adoption")
        if task == "report":
            return report(output, identity, write=True)
        subset = [
            c for c in cases(cfg["multi_epoch"]) if task in (case_id(c), task_id(c))
        ]
        if not subset:
            raise ValueError(f"Unknown evaluation task {task}")
        dest = output / "scores"
        dest.mkdir(parents=True, exist_ok=True)
        for case in subset:
            if _receipt(output, case, identity):
                continue
            _, _, _, z, periods = case
            geo = {"redshift": z, "box_len": 256.0, "periods": periods}
            predictions = {
                "front": partial(legacy.forecast, prior, threads=threads, **geo),
                "distilled": partial(emulator.predict, student, **geo),
            }
            if cfg.get("spatial"):
                for name in spatial.MODELS:
                    api = spatial.module(name)
                    m = api.load(output / (name + ".json"))
                    predictions[name] = partial(api.predict, m, **geo)
            row = score_case(
                case, predictions, inputs_for(case, study, work, fine, coarse)
            )
            _save(
                dest / (case_id(case) + ".json"),
                data.signed({**row, "identity": identity}),
            )


def report(output: Path, identity: dict | None, *, write: bool) -> dict:
    """Aggregate all fields, paired slope contrasts, and adjacent-redshift changes."""
    missing, rows, pairs = [], [], {}
    cfg = data.read_result(output / "campaign.json")
    methods = (*METHODS, *spatial.MODELS) if cfg.get("spatial") else METHODS
    selected = spatial.PRIMARY if cfg.get("spatial") else "distilled"
    metrics = {n: [] for n in methods}
    failed = {n: [] for n in methods}
    full = cfg["multi_epoch"]
    for case in cases(full):
        cohort, seed, arm, z, p = case
        row = _receipt(output, case, identity) if identity else None
        if not row:
            missing.append(case_id(case))
            continue
        rows.append((case, row))
        pairs.setdefault((cohort, seed, z, p), {})[arm] = row["methods"]
        for name in methods:
            d = row["methods"][name]
            gates = {**d["gates"], "source_response": d["response"]["pass"]}
            metrics[name].append(d)
            if not all(gates.values()):
                failed[name].append(
                    {
                        "case": case_id(case),
                        "failed": [k for k, v in gates.items() if not v],
                    }
                )
    contrasts = []
    for (cohort, seed, z, p), pair in pairs.items():
        if len(pair) != len(data.ARMS):
            continue
        comparisons = {}
        for n in methods:
            c = _contrast(pair["rising"][n], pair["falling"][n])
            for quantity in ("volume", "mass"):
                c[quantity]["rising_minus_falling_pp"] = c[quantity].pop(
                    "dense_minus_diffuse_pp"
                )
            comparisons[n] = c
            if not c["pass"]:
                failed[n].append(
                    {
                        "seed": seed,
                        "z": z,
                        "cohort": cohort,
                        "periods": p,
                        "failed": ["slope"],
                    }
                )
        contrasts.append(
            {
                "cohort": cohort,
                "seed": seed,
                "z": z,
                "periods": p,
                "models": comparisons,
            }
        )
    summary = {}
    for n, ds in metrics.items():
        if ds:
            summary[n] = {
                "fields": len(ds),
                "mean_mae": float(np.mean([d["mae"] for d in ds])),
                "mean_rmse": float(np.mean([d["rmse"] for d in ds])),
                "all_shells_power_passed": sum(d["power"]["pass"] for d in ds),
                "primary_power_passed": sum(d["power"]["primary_pass"] for d in ds),
                "grid_passed": sum(d["gates"]["grid"] for d in ds),
                "objects_passed": sum(d["gates"]["objects"] for d in ds),
                "stable_islands_found": sum(
                    d["islands"]["stable_teacher_islands_recovered"] for d in ds
                ),
                "stable_islands": sum(
                    d["islands"]["stable_teacher_islands"] for d in ds
                ),
                "false_islands": sum(d["islands"]["false_islands"] for d in ds),
                "worst_raw_power_error": max(
                    (
                        d["power"]["raw_max"]
                        for d in ds
                        if d["power"]["raw_max"] is not None
                    ),
                    default=None,
                ),
                "worst_normalized_power_error": max(
                    (
                        d["power"]["normalized_max"]
                        for d in ds
                        if d["power"]["normalized_max"] is not None
                    ),
                    default=None,
                ),
                "max_ledger_residual": max(d["relative_photon_residual"] for d in ds),
            }
    ratios = [
        r["methods"]["distilled"]["median_wall_seconds"]
        / r["methods"]["front"]["median_wall_seconds"]
        for _, r in rows
    ]
    elapsed = median(ratios) if ratios else None
    relative = (
        {
            n: median(
                [
                    r["methods"][n]["median_wall_seconds"]
                    / r["methods"]["distilled"]["median_wall_seconds"]
                    for _, r in rows
                ]
            )
            for n in methods
        }
        if rows
        else {}
    )
    histories = {
        str(seed): {
            n: history.changes(
                [
                    (z, arm, row["methods"][n])
                    for (group, sid, arm, z, _p), row in rows
                    if group == "history" and sid == seed
                ],
                data.EPOCHS,
                data.ARMS,
            )
            for n in methods
        }
        for seed in (data.HISTORY_SEEDS if full else ())
    }
    result = {
        "schema": "paired-distilled-L256-v1",
        "scope": "full" if full else "late-only",
        "output": str(output),
        "model_identity": identity,
        "selected": selected,
        "selected_checkpoint": str(
            output / ((selected if selected != "distilled" else "emulator") + ".json")
        ),
        "complete": not missing,
        "completed": len(rows),
        "expected": len(rows) + len(missing),
        "missing": missing,
        "summary": summary,
        "failed_gates": failed,
        "slopes": contrasts,
        "adjacent_redshift_steps": histories,
        "median_distilled_over_front_wall": elapsed,
        "median_over_distilled_wall": relative,
        "all_scientific_gates_pass": not missing and not failed[selected],
        "at_least_as_fast_as_front": (
            median(
                r["methods"][selected]["median_wall_seconds"]
                / r["methods"]["front"]["median_wall_seconds"]
                for _, r in rows
            )
            <= 1
            if rows
            else None
        ),
    }
    if write:
        _save(output / "summary.json", data.signed(result))
    sys.stdout.write(
        f"Scored {len(rows)}/{result['expected']}. Model {result['selected_checkpoint']}. Report {output / 'summary.json'}.\n"
    )
    return result


def _live_legacy_scores(
    output: Path, pending: list[Case], field_jobs: dict[Case, list[str]]
) -> dict[str, str]:
    """Reconnect already-queued older groups and singles before scheduling missing fields."""
    file = output / "successor_jobs.json"
    if not file.is_file():
        return {}
    deps = {}
    for case in pending:
        deps.setdefault(task_id(case), set()).update(field_jobs.get(case, ()))
    live = {}
    with campaign._lock(output, "successor_jobs"):
        jobs = json.loads(file.read_text())
        for key in sorted(deps.keys() & jobs.keys()):
            attempt = jobs[key][-1]
            # Per-field jobs submitted by this driver have recorded dependencies.
            if "dependencies" not in attempt:
                job = campaign.current_job(attempt)
                if job and campaign._covers_dependencies(job, attempt, deps[key]):
                    live[key] = job
                    attempt["verified_dependencies"] = sorted(deps[key])
        _save(file, jobs)
    return live


# Keep qsub -W depend requests short even when all 206 fields are pending.
REPORT_FANIN = 24


def _report_dependencies(output, registered, scores, prepare, launch):
    """Reuse a covering flat report, or submit a bounded tree of PBS afterok joins."""
    direct = list(dict.fromkeys([*prepare, *scores.values()]))
    registry = output / "successor_jobs.json"
    previous_joins = False
    if registry.is_file():
        with campaign._lock(output, "successor_jobs"):
            jobs = campaign._read(registry)
            previous_joins = any(task.startswith("report_join_") for task in jobs)
            attempts = jobs.get("report", [])
            if attempts:
                previous = attempts[-1]
                # An earlier flat qsub might have reached PBS before its ID was saved.
                # Recover by name only if the recorded direct parents could cover this run.
                if "dependencies" not in previous or set(direct) <= set(
                    previous["dependencies"]
                ):
                    live = campaign.current_job(previous)
                    covers = live and campaign._covers_dependencies(
                        live, previous, direct
                    )
                    if covers and "dependencies" not in previous:
                        previous["verified_dependencies"] = sorted(direct)
                    _save(registry, jobs)
                    if covers:
                        return live
    if len(direct) <= REPORT_FANIN and not previous_joins:
        return launch("report", direct, metadata=True)

    # Fixed case positions keep a partially completed group's identity on resubmission.
    # An afterok only needs still-pending parents; completed fields have signed receipts.
    layer = [scores.get(case) for case in registered]
    level = 0
    while len(layer) + len(prepare) > REPORT_FANIN:
        next_layer = []
        for group, start in enumerate(range(0, len(layer), REPORT_FANIN)):
            parents = list(
                dict.fromkeys(p for p in layer[start : start + REPORT_FANIN] if p)
            )
            join = (
                launch(f"report_join_{level}_{group}", parents, metadata=True)
                if parents
                else None
            )
            next_layer.append(join)
        layer = next_layer
        level += 1
    return launch(
        "report",
        list(dict.fromkeys([*prepare, *(j for j in layer if j)])),
        metadata=True,
    )


def schedule_after_training(
    output: Path,
    cfg: dict,
    train_jobs: list[str],
    reference_jobs: list[str],
    *,
    worker_revision: str | None = None,
    field_jobs: dict[Case, list[str]] | None = None,
) -> str | None:
    """Queue spatial validation behind pending PBS jobs without opening fields or weights."""
    if not cfg.get("spatial") or not cfg.get("trained"):
        raise ValueError("Spatial validation requires its standalone training campaign")
    output = output.resolve()
    repo = Path(__file__).resolve().parents[3]
    worker_revision = worker_revision or cfg["revision"]
    metadata_resources = "ncpus=1,mem=8GB,jobfs=1GB,walltime=01:00:00"

    def launch(task, deps, *, metadata=False):
        env = {
            "PC_DISTILLED_TASK": task,
            "PC_DISTILLED_OUTPUT": str(output),
            "PC_DISTILLED_REVISION": worker_revision,
            "PC_DISTILLED_RUNTIME": cfg["runtime"],
        }
        options = {"resources": metadata_resources} if metadata else {}
        if task.startswith("report_join_"):
            options["resources"] = "ncpus=1,mem=1GB,jobfs=1GB,walltime=00:05:00"
        return campaign._launch(
            repo,
            worker_revision,
            output,
            task,
            WORKER,
            env,
            deps,
            check_dependencies=True,
            **options,
        )

    with campaign._lock(output, "submit"):
        campaign._pin(output / "campaign.json", data.signed(cfg))
        registered = list(cases(cfg["multi_epoch"]))
        # Signed score contents and model identities are verified by the report worker.
        # On resubmission, checking their atomic paths here avoids loading full coevals.
        pending = [
            c
            for c in registered
            if not (output / "scores" / (case_id(c) + ".json")).is_file()
        ]
        upstream = list(dict.fromkeys([*train_jobs, *reference_jobs]))
        adopted = _adopted_identity(output, cfg)
        summary = output / "summary.json"
        if (
            not upstream
            and adopted is not None
            and spatial.ready(output, True)
            and summary.is_file()
        ):
            record = data.read_result(summary)
            if (
                record["complete"]
                and record["output"] == str(output)
                and record["model_identity"] == adopted
                and record["expected"] == record["completed"] == len(registered)
                and not record["missing"]
                and not pending
            ):
                return None

        prepare = []
        if upstream or adopted is None or not spatial.ready(output, True):
            prepare.append(launch("adopt", upstream, metadata=True))
        wave = recovery.CURRENT.get()
        if wave and (prepare or any((field_jobs or {}).values())):
            return recovery.PENDING
        legacy = {} if wave else _live_legacy_scores(output, pending, field_jobs or {})
        scores = {}
        for case in pending:
            if task_id(case) in legacy:
                scores[case] = legacy[task_id(case)]
            else:
                inputs = (field_jobs or {}).get(case, ())
                scores[case] = launch(
                    case_id(case), list(dict.fromkeys([*prepare, *inputs]))
                )
        if wave:
            return recovery.PENDING if scores else launch("report", [], metadata=True)
        return _report_dependencies(output, registered, scores, prepare, launch)


def schedule(output: Path, cfg: dict) -> None:
    """Deduplicate PBS submissions and make evaluation depend on the frozen checkpoint."""
    repo = Path(__file__).resolve().parents[3]
    with campaign._lock(output, "submit"):
        campaign._pin(output / "campaign.json", data.signed(cfg))
        for key in (
            ("study", "work", "previous", "fine", "coarse")
            if cfg["multi_epoch"]
            else ("study", "work", "previous")
        ):
            if not Path(cfg[key]).is_dir():
                raise FileNotFoundError(
                    f"Missing {key} archive at {cfg[key]}; use the run action to complete the reference campaign"
                )

        def launch(task, deps=()):
            env = {
                "PC_DISTILLED_TASK": task,
                "PC_DISTILLED_OUTPUT": str(output),
                "PC_DISTILLED_REVISION": cfg["revision"],
                "PC_DISTILLED_RUNTIME": cfg["runtime"],
            }
            return campaign._launch(
                repo, cfg["revision"], output, task, WORKER, env, deps
            )

        identity = None
        if cfg.get("spatial"):
            spatial.adopt(output, Path(cfg["trained"]), revision=cfg["revision"])
        if spatial.ready(output, cfg.get("spatial", False)):
            _, _, identity = _models(Path(cfg["previous"]), Path(cfg["work"]), output)
        training_ids = {}
        if cfg["multi_epoch"] and not identity:
            for task, (path, deps, _) in _training_jobs(output).items():
                if not path.exists():
                    training_ids[task] = launch(
                        task, [training_ids.get(d) for d in deps]
                    )
        fit_job = None if identity else launch("fit", list(training_ids.values()))
        todo = sorted(
            {
                task_id(c)
                for c in cases(cfg["multi_epoch"])
                if not _receipt(output, c, identity)
            }
        )
        deps = [launch(t, [fit_job]) for t in todo]
        if deps:
            launch("report", deps)
        else:
            report(output, identity, write=True)


def watch(output: Path) -> dict:
    """Wait for independent field results, reporting failed PBS jobs and logs."""
    last = None
    while True:
        cfg, (_, work, previous, _, _) = _config(output)
        have_model = spatial.ready(output, cfg.get("spatial", False))
        if have_model:
            _, _, identity = _models(previous, work, output)
            undone = {
                task_id(c)
                for c in cases(cfg["multi_epoch"])
                if not _receipt(output, c, identity)
            }
        else:
            undone = {"fit"}
            if cfg["multi_epoch"]:
                undone.update(
                    task
                    for task, (path, _, _) in _training_jobs(output).items()
                    if not path.exists()
                )
        if not undone:
            return report(output, identity, write=True)
        if len(undone) != last:
            sys.stdout.write(f"{len(undone)} pending task groups in {output}\n")
            sys.stdout.flush()
            last = len(undone)
        failed = campaign._terminal(
            [(output / "successor_jobs.json", t) for t in sorted(undone)]
        )
        if failed:
            # A worker may have atomically published its final output between the scan and qstat.
            task = failed[0][1]
            if (
                task.startswith("training_")
                and _training_jobs(output)[task][0].is_file()
            ):
                continue
            if task == "fit" and spatial.ready(output, cfg.get("spatial", False)):
                continue
            if have_model and all(
                _receipt(output, c, identity)
                for c in cases(cfg["multi_epoch"])
                if task_id(c) == task
            ):
                continue
            raise SystemExit(failed[1])
        time.sleep(60)


def main() -> None:
    """Run the PBS submission, worker, monitoring or report command."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("submit", "worker", "watch", "status"))
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--previous", type=Path)
    cli.add_argument("--revision")
    cli.add_argument("--late-only", action="store_true")
    cli.add_argument("--spatial", action="store_true")
    cli.add_argument("--trained", type=Path)
    cli.add_argument("--task")
    cli.add_argument("--threads", type=int, default=1)
    args = cli.parse_args()
    output = args.output.resolve()
    if args.action == "worker":
        _worker(output, args.task, args.threads)
    elif args.action == "submit":
        previous = args.previous.resolve()
        upstream = json.loads((previous / "campaign.json").read_text())
        if (
            previous.name != REFERENCE
            or upstream["revision"] != REFERENCE
            or Path(upstream["work"]).name != PARENT
        ):
            raise ValueError("Wrong reference revision or training split")
        cfg = {k: upstream[k] for k in ("study", "work", "fine", "coarse")}
        cfg.update(
            multi_epoch=not args.late_only,
            previous=str(previous),
            revision=args.revision,
            runtime=json.loads((Path(cfg["study"]) / "campaign.json").read_text())[
                "parent"
            ],
        )
        if args.spatial:
            cfg["spatial"] = True
            if args.trained is None:
                cli.error(
                    "--spatial requires the registered standalone --trained directory"
                )
            cfg["trained"] = str(args.trained.resolve())
        schedule(output, cfg)
    elif args.action == "watch":
        watch(output)
    elif (output / "campaign.json").is_file() and spatial.ready(
        output, data.read_result(output / "campaign.json").get("spatial", False)
    ):
        _, (_, work, previous, _, _) = _config(output)
        report(output, _models(previous, work, output)[2], write=False)
    else:
        sys.stdout.write(
            f"Awaiting fitted emulator at {output / 'emulator.json'}. Report {output / 'summary.json'}.\n"
        )


if __name__ == "__main__":
    main()
