"""Submit and monitor disjoint late calibration, inference screens and 48-epoch validation."""

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from statistics import median

from research.pc_transfer_emulator.fesc_validation.submit import current_job
from research.pc_transfer_emulator.gadi_campaign.submit import JOB_ID, _pbs, _save
from research.pc_transfer_emulator.validated.run import write

from . import island_study_gadi as old
from . import island_v3_epochs as controlled
from . import island_v3_gadi_data as data
from .island_revision_gadi import STUDY_COMMIT
from .island_study_watch import completed_doses, require_restart
from .island_v3_study import MODELS
from .pretraining_audit import SPLITS

SCRIPT = "research/pc_transfer_emulator/photon_accounting/island_v3_gadi.pbs"
MODES = ("late", "screen", "anchors", "history")


def _plan(mode, seeds):
    if mode not in MODES or not seeds or set(seeds) - set(data.HISTORY_SEEDS):
        raise ValueError("Unregistered validation campaign")
    # Each phase has explicit prerequisites. History labels are acquired only after the lock.
    refine = [
        ("transport", s, data.LATE, a, 1536)
        for s in data.DEVELOPMENT
        for a in data.ARMS
    ]
    fits = [("fit", name) for name in (*MODELS, "incumbent")]
    validation = [
        ("validate", seed, arm) for seed in SPLITS["validation"] for arm in data.ARMS
    ]
    validation += [("controlled", arm) for arm in controlled.ARMS]
    late_tests = [("score", s, data.LATE) for s in SPLITS["blind"]] + [("focus",)]
    phases = [refine, fits, validation, [("lock",)], late_tests]
    if mode == "late":
        return phases
    epochs = data.ANCHORS if mode == "anchors" else data.EPOCHS
    phases.append(
        [
            ("native", s, sc)
            for s in seeds
            for sc in ("fid_flat", "fid_falling", "fid_rising")
        ]
    )
    if mode == "screen":
        phases.append([("screen", s, z) for s in seeds for z in epochs])
    else:
        phases.append(
            [
                ("transport", s, z, a, d)
                for s in seeds
                for z in epochs
                for a in data.ARMS
                for d in (384, 1536)
            ]
        )
        phases.append([("score", s, z) for s in seeds for z in epochs])
    return phases


def _name(task):
    op, *args = task
    if op == "transport":
        return data.reference_case(*args)
    if op == "native":
        return f"native_{args[0]}_{args[1]}"
    if op == "focus":
        return "focus_107097_rising"
    if op in ("fit", "validate", "controlled", "lock"):
        return "_".join(str(x) for x in task)
    return f"{op}_seed{args[0]}_z{args[1]:g}"


def _receipt(work, task):
    op, *args = task
    if op == "transport":
        return work / _name(task) / "result.json"
    if op == "native":
        return work / "original" / str(args[0]) / args[1] / "ready.json"
    return work / ("selection.json" if op == "lock" else _name(task) + ".json")


def _complete(work, task):
    # Workers publish atomically; summary checks the final signed results.
    return _receipt(work, task).is_file()


def _manifest(study, work):
    cfg = json.loads((study / "campaign.json").read_text())
    if study.name != STUDY_COMMIT or cfg["commit"] != study.name:
        raise ValueError("Wrong pinned L256 source study")
    supplied = os.getenv("PC_ISLAND_V3_DEVREF")
    return {
        "controlled_development_seed": controlled.DEVELOPMENT_SEED,
        "controlled_development_reference": str(Path(supplied).resolve())
        if supplied
        else None,
        "commit": work.name,
        "study": str(study),
        "parent": cfg["parent"],
        "seeds": list(data.HISTORY_SEEDS),
        "train": list(SPLITS["train"]),
        "validation": list(SPLITS["validation"]),
        "regression": list(SPLITS["blind"]),
        "epochs": list(data.EPOCHS),
        "anchors": list(data.ANCHORS),
    }


def _worker(study, work, name, threads):
    if json.loads((work / "campaign.json").read_text()) != _manifest(study, work):
        raise ValueError("Worker inputs or task registration changed")
    tasks = [
        t
        for mode in ("screen", "history")
        for group in _plan(mode, data.HISTORY_SEEDS)
        for t in group
    ]
    candidates = {_name(task): task for task in tasks}
    task = candidates[name]
    if _complete(work, task):
        data.read_result(_receipt(work, task))
        return
    op, *args = task
    if op == "native":
        data.native_series(work, *args)
    elif op == "transport":
        data.transport(study, work, *args, threads)
    else:
        from . import island_v3_gadi_score as scoring

        if op == "fit":
            scoring.fit_candidate(study, work, *args, threads)
        elif op == "controlled":
            scoring.validate_controlled(work, *args, threads)
        elif op == "validate":
            scoring.validate_arm(study, work, *args, threads)
        elif op == "lock":
            scoring.lock_model(study, work, threads)
        elif op == "focus":
            scoring.historical_focus(study, work, threads)
        else:
            scoring.evaluate(study, work, *args, threads, with_reference=op == "score")
    data.read_result(_receipt(work, task))


def _summary(work, mode, seeds):
    epochs = data.ANCHORS if mode == "anchors" else data.EPOCHS
    scoring = "screen" if mode == "screen" else "score"
    targets = [("score", s, data.LATE) for s in SPLITS["blind"]]
    if mode != "late":
        targets += [(scoring, s, z) for s in seeds for z in epochs]
    missing = [_name(t) for t in targets if not _complete(work, t)]
    selection_path = _receipt(work, ("lock",))
    selection_hash = (
        data.teacher._checksum(data.read_result(selection_path))
        if selection_path.exists()
        else None
    )
    focus_path = _receipt(work, ("focus",))
    focus = data.read_result(focus_path) if focus_path.exists() else None
    if focus is None:
        missing.append(_name(("focus",)))
    elif focus["selection_sha256"] != selection_hash or (
        focus["seed"],
        focus["slope"],
        focus["z"],
    ) != (107097, "rising", data.LATE):
        raise ValueError("Historical case and model lock do not match")
    all_rows = []
    for target in targets:
        if not _complete(work, target):
            continue
        row = data.read_result(_receipt(work, target))
        if (row["scope"], row["seed"], row["z"]) != target or set(row["arms"]) != set(
            data.ARMS
        ):
            raise ValueError(f"Mislabeled or unpaired coeval at {_name(target)}")
        if selection_hash is None or any(
            a["selection_sha256"] != selection_hash for a in row["arms"].values()
        ):
            raise ValueError(f"Coeval and model lock do not match at {_name(target)}")
        all_rows.append(row)
    history = [r for r in all_rows if r["seed"] in seeds]
    expected = {(s, z) for s in seeds for z in data.EPOCHS}
    fine = {
        (r["seed"], r["z"])
        for r in history
        if all("reference" in a for a in r["arms"].values())
    }
    rows = [a for r in all_rows for a in r["arms"].values()]
    scores = [a["score"] for a in rows if "score" in a]
    responses = [a["response"] for a in rows if "response" in a]
    times = [a["runtime"]["selected_over_incumbent"] for a in rows if "runtime" in a]
    timing = median(times) if times else None
    expected_times = len(data.ARMS) * sum(
        op == "score" and z == data.LATE for op, _, z in targets
    )
    valid = bool(rows) and all(a["model_supported"] for a in rows)
    science = (
        all(v["scientific_pass"] for v in scores)
        and len(scores) == len(rows)
        and bool(scores)
    )
    monotone = (
        all(v["pass"] for v in responses)
        and len(responses) == len(rows)
        and bool(responses)
    )
    slopes = bool(all_rows) and all(
        r["slopes"].get("within_one_pp", False) for r in all_rows
    )
    docs = {
        "mode": mode,
        "requested_seeds": list(seeds),
        "selection_sha256": selection_hash,
        "historical_focus": None
        if focus is None
        else {k: focus[k] for k in ("seed", "z", "slope", "regions", "score")},
        "regression_seeds": list(SPLITS["blind"]),
        "execution_complete": not missing,
        "missing": missing,
        "full_epoch_reference_coverage": fine == expected,
        "prospective_paired_reference_epochs": len(fine),
        "expected_prospective_paired_reference_epochs": len(expected),
        "science_fields_passed": sum(v["scientific_pass"] for v in scores),
        "science_fields_evaluated": len(scores),
        "supported": valid,
        "scientific_pass": science,
        "monotone_response_pass": monotone,
        "slope_volume_and_mass_pass": slopes,
        "timed_late_fields": len(times),
        "expected_timed_late_fields": expected_times,
        "median_timed_late_runtime_ratio": timing,
        "full_certification_passed": (
            not missing
            and focus is not None
            and focus["score"]["scientific_pass"]
            and fine == expected
            and valid
            and science
            and monotone
            and slopes
            and len(times) == expected_times
            and timing is not None
            and timing <= 1
        ),
        "by_epoch": [
            {
                "seed": r["seed"],
                "z": r["z"],
                "slopes": r["slopes"],
                "fields": {
                    a: {
                        "supported": v["model_supported"],
                        "scientific": v.get("score", {}).get("scientific_pass"),
                        "gates": v.get("score", {}).get("gates"),
                        "response": v.get("response", {}).get("pass"),
                        "error": v.get("error"),
                    }
                    for a, v in r["arms"].items()
                },
            }
            for r in all_rows
        ],
    }
    return docs


def _calibration_status(work):
    lines = []
    for candidate in (*MODELS, "incumbent"):
        path = _receipt(work, ("fit", candidate))
        if path.exists():
            fit = data.read_result(path)
            lines.append(
                f"{candidate} fit: {fit['wall_seconds']:.0f}s, process peak {fit['worker_peak_rss_MiB']:.0f} MiB, "
                + (fit.get("fit_error") or "complete")
            )
    if _receipt(work, ("lock",)).exists():
        selected = data.read_result(_receipt(work, ("lock",)))
        lines.append(f"Locked model {selected['selected']}")
    for seed in SPLITS["validation"]:
        for arm in data.ARMS:
            val = _receipt(work, ("validate", seed, arm))
            if val.exists():
                for model, row in data.read_result(val)["results"].items():
                    values = row.get("score")
                    failed = (
                        (
                            [
                                gate
                                for gate, passed in values["gates"].items()
                                if not passed
                            ]
                            + (
                                []
                                if values["response"]["pass"]
                                else ["fluence_response"]
                            )
                        )
                        if values
                        else [row["failure"]]
                    )
                    if failed:
                        lines.append(
                            f"Validation {seed} {arm}, {model}: " + ", ".join(failed)
                        )
    for arm in controlled.ARMS:
        path = _receipt(work, ("controlled", arm))
        if path.exists():
            for name, results in data.read_result(path)["results"].items():
                failed = [
                    str(r["identity"]["z"])
                    for r in results
                    if not (
                        r["score"]
                        and r["score"]["scientific_pass"]
                        and r["score"]["response"]["pass"]
                    )
                ]
                lines.append(
                    f"N8 development {controlled.DEVELOPMENT_SEED}, {arm}, {name}: failed epochs {', '.join(failed) or 'none'}"
                )
    return lines


def _print_progress(work, mode, seeds):
    lines = []
    plan = _plan(mode, seeds)
    result = _summary(work, mode, seeds)
    lines.append(f"Directory {work}")
    for group in plan:
        count = sum(_complete(work, t) for t in group)
        lines.append(f"{'/'.join(sorted({t[0] for t in group}))}: {count}/{len(group)}")
    lines.append(
        f"Paired prospective reference epochs {result['prospective_paired_reference_epochs']}/{result['expected_prospective_paired_reference_epochs']}, full pass {result['full_certification_passed']}"
    )
    lines += _calibration_status(work)
    calls = {}
    for row in result["by_epoch"]:
        case = f"{row['seed']} z={row['z']:g}"
        for arm, field in row["fields"].items():
            label = f"{case} {arm}"
            for gate, passed in (field["gates"] or {}).items():
                if not passed:
                    calls.setdefault(gate, []).append(label)
            if field["response"] is False:
                calls.setdefault("fluence_response", []).append(label)
            if not field["supported"]:
                calls.setdefault("forecast", []).append(f"{label} ({field['error']})")
        if row["slopes"].get("within_one_pp") is False:
            calls.setdefault("paired_slope", []).append(case)
    for gate, failed in sorted(calls.items()):
        lines.append(f"{gate} failed ({len(failed)}): " + ", ".join(failed))
    focus = result["historical_focus"]
    if focus is not None:
        flags = [k for k, v in focus["score"]["gates"].items() if not v]
        lines.append(
            f"107097 z=6.5 rising whole-field failed gates: {', '.join(flags) or 'none'}"
        )
        for name, region in focus["regions"].items():
            lines.append(
                f"107097 rising {name}, {region['cells']} cells, MAE vs 1536: "
                f"incumbent {region['forecasts']['incumbent']['mae_to_1536']}, selected {region['forecasts']['selected']['mae_to_1536']}"
            )
    if result["timed_late_fields"]:
        lines.append(
            f"Late selected/incumbent median runtime {result['median_timed_late_runtime_ratio']:.3g} ({result['timed_late_fields']}/{result['expected_timed_late_fields']} fields)"
        )
    if (work / "jobs.json").exists():
        jobs = json.loads((work / "jobs.json").read_text())
        lines.append(
            f"Submitted attempts {sum(map(len, jobs.values()))}. Logs {work / 'logs'}"
        )
    sys.stdout.write("\n".join(lines) + "\n")
    return result


def _tick(repo, study, work, phases, limit):
    pending = next(
        (
            [t for t in g if not _complete(work, t)]
            for g in phases
            if any(not _complete(work, t) for t in g)
        ),
        [],
    )
    if not pending:
        return True
    with (work / "submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        histfile = work / "jobs.json"
        hist = json.loads(histfile.read_text()) if histfile.exists() else {}
        script = None
        active = set()
        # Also account for jobs from another mode paused at a previous stage.
        for key, attempts in hist.items():
            if attempts and not attempts[-1].get("ended"):
                job = current_job(attempts[-1])
                if job:
                    active.add(key)
        _save(histfile, hist)
        for t in pending:
            name = _name(t)
            if name in active or _complete(work, t):
                continue
            if len(active) >= limit:
                break
            attempts = hist.setdefault(name, [])
            if attempts and not attempts[-1].get("manual_retry"):
                if t[0] == "transport":
                    require_restart(work, name, attempts[-1])
                else:
                    raise RuntimeError(
                        f"Job {name} stopped without its result. Inspect {attempts[-1]['log']}."
                    )
            log = work / "logs" / f"{name}.{len(attempts) + 1}.log"
            token = hashlib.sha256(
                f"{work}/{name}/{len(attempts)}".encode()
            ).hexdigest()[:12]
            attempt = {"name": "v3" + token, "log": str(log)}
            if t[0] == "transport":
                attempt["starting_dose"] = completed_doses(work, name)
            if script is None:
                script = subprocess.check_output(
                    ["git", "-C", repo, "show", f"{work.name}:{SCRIPT}"], text=True
                )
            attempts.append(attempt)
            _save(histfile, hist)
            cfg = json.loads((work / "campaign.json").read_text())
            env = {
                "PCV3_WORK": str(work),
                "PCV3_STUDY": str(study),
                "PCV3_PARENT": cfg["parent"],
                "PCV3_TASK": name,
            }
            if cfg.get("controlled_development_reference"):
                env["PC_ISLAND_V3_DEVREF"] = cfg["controlled_development_reference"]
            # The source-centred folded teacher uses OpenMP. The event encoder runs
            # on one core. Its temporary frontier and coeval timelines need memory
            # even when most of the allocated CPU cores are idle.
            alloc = (
                ["-l", "ncpus=16,mem=64GB,jobfs=8GB,walltime=24:00:00"]
                if t[0] != "transport"
                else []
            )
            if t[0] == "controlled":
                alloc = ["-l", "ncpus=4,mem=16GB,jobfs=8GB,walltime=24:00:00"]
            submit = _pbs(
                [
                    "qsub",
                    *alloc,
                    "-N",
                    attempt["name"],
                    "-o",
                    str(log),
                    "-v",
                    ",".join(env),
                ],
                env={**os.environ, **env},
                cwd=repo,
                input=script,
            )
            job = submit.stdout.strip()
            if submit.returncode or not JOB_ID.fullmatch(job):
                raise RuntimeError(
                    f"qsub failed for {name}: {submit.stderr} {submit.stdout}"
                )
            attempt["job_id"] = job
            _save(histfile, hist)
            active.add(name)
            sys.stdout.write(f"{name} {job}\n")
        sys.stdout.flush()
    return False


def _prerequisite(repo, study, angular):
    if not old._complete(study, "report"):
        manifest = study / "campaign.json"
        if manifest.exists():
            angular = Path(json.loads(manifest.read_text())["angular"])
        design = old._design(study, angular)
        sys.stdout.write(
            f"Original study incomplete; reusing checkpoints for the original 33 transports and report at {study}\n"
        )
        sys.stdout.flush()
        while not old._complete(study, "report"):
            try:
                old._watch(repo, study, design)
            except SystemExit as exc:
                if str(exc) != f"Another watch process is monitoring {study}":
                    raise
                time.sleep(300)


def main():
    """Inspect a fixed costed design or run its PBS sequence."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=(*MODES, "plan", "status", "worker"))
    cli.add_argument("--study", required=True, type=Path)
    cli.add_argument("--work", type=Path)
    cli.add_argument(
        "--retry", help="Manually retry one stopped task after checking its log"
    )
    cli.add_argument("--task")
    cli.add_argument(
        "--mode",
        choices=MODES,
        default="history",
        help="Scope to inspect in status mode",
    )
    cli.add_argument("--seeds", choices=(1, 2), type=int, default=1)
    cli.add_argument("--lanes", type=int, default=4)
    args = cli.parse_args()
    if args.lanes < 1:
        cli.error("Use at least one concurrent PBS slot")
    study = args.study.resolve()
    if args.action == "worker":
        _worker(study, args.work.resolve(), args.task, int(os.environ["PBS_NCPUS"]))
        return
    repo = Path(__file__).resolve().parents[3]
    commit = subprocess.check_output(
        ["git", "-C", repo, "rev-parse", "HEAD"], text=True
    ).strip()
    work = (
        Path(os.getenv("PC_ISLAND_V3_ROOT", study.parent.parent / "pc_island_v3_L256"))
        / commit
    )
    seeds = data.HISTORY_SEEDS[: args.seeds]
    totals = {
        mode: {
            kind: sum(t[0] == kind for g in _plan(mode, seeds) for t in g)
            for kind in (
                "transport",
                "native",
                "fit",
                "validate",
                "controlled",
                "lock",
                "score",
                "focus",
                "screen",
            )
        }
        for mode in MODES
    }
    if args.action == "plan":
        sys.stdout.write(
            json.dumps(
                {
                    "study": str(study),
                    "output": str(work),
                    "seeds": seeds,
                    "cumulative_tasks": totals,
                    "job_request": {
                        "folded_transport": "32 CPUs, 128 GB, 24 h; resumable per dose",
                        "controlled_validation": "4 CPUs, 16 GB, 24 h per source arm (7 paired angular fields each)",
                        "all_other_tasks": "16 CPUs, 64 GB, 24 h; one event encoder thread",
                        "native_geometry": "128^3 coeval, 384^3 ICs, 1 native evolution thread",
                    },
                    "concurrent_slots": args.lanes,
                },
                indent=2,
            )
            + "\n"
        )
        return
    if args.action == "status":
        _print_progress(work, args.mode, seeds)
        return
    (work / "logs").mkdir(parents=True, exist_ok=True)
    with (work / "watch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Another V3 watch process is running at {work}") from None
        sys.stdout.write(
            f"Output {work}. Cumulative {args.action} task counts {totals[args.action]}. Concurrent slots {args.lanes}.\n"
        )
        sys.stdout.flush()
        angular = Path(
            os.getenv(
                "PC_ISLAND_ANGULAR",
                study.parent.parent
                / "pc_angular_checks_L256_v1"
                / old.COMPLETED_ANGULAR_COMMIT,
            )
        )
        _prerequisite(repo, study, angular)
        manifest = _manifest(study, work)
        path = work / "campaign.json"
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise ValueError("Changed Gadi inputs or registered histories")
        _save(path, manifest)
        plan = _plan(args.action, seeds)
        if args.retry:
            known = {_name(t): t for phase in plan for t in phase}
            if args.retry not in known:
                raise SystemExit("The requested retry is outside this action")
            with (work / "submit.lock").open("a") as slock:
                fcntl.flock(slock, fcntl.LOCK_EX)
                hist_path = work / "jobs.json"
                histories = json.loads(hist_path.read_text())
                prior = histories[args.retry][-1]
                if current_job(prior) or _complete(work, known[args.retry]):
                    raise SystemExit("The requested task is live or complete")
                prior["manual_retry"] = True
                _save(hist_path, histories)
        while not _tick(repo, study, work, plan, args.lanes):
            time.sleep(300)
        result = _summary(work, args.action, seeds)
        final = work / f"summary_{args.action}_{len(seeds)}seeds.json"
        write(final, data.signed(result))
        sys.stdout.write(
            f"Results: {final}\nFull certification: {result['full_certification_passed']}\n"
        )


if __name__ == "__main__":
    main()
