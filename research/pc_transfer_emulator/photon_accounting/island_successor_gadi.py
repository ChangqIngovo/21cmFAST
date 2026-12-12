"""Reuse the C2 256 cMpc campaign to evaluate an independently calibrated front correction."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
import time
from contextlib import contextmanager
from pathlib import Path
from statistics import median

from research.pc_transfer_emulator.fesc_validation.submit import current_job
from research.pc_transfer_emulator.gadi_campaign.submit import JOB_ID, _pbs, _save

from . import island_pbs_recovery as recovery
from . import island_successor_gadi_score as long
from . import island_teacher_path_gadi as teachers
from . import island_v3_gadi_data as data
from . import island_v3_pilot as pilot

WORKER = "research/pc_transfer_emulator/photon_accounting/island_successor_gadi.pbs"


@contextmanager
def _lock(root, name):
    root.mkdir(parents=True, exist_ok=True)
    with (root / (name + ".lock")).open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def _read(path):
    return json.loads(path.read_text())


def _pin(path, cfg):
    if path.exists() and _read(path) != cfg:
        raise ValueError(f"Configuration differs from the pinned campaign at {path}")
    if not path.exists():
        _save(path, cfg)


def _parent(study, root, explicit):
    from .island_path_forecast import load_bundle

    pinned = root / "7b3a1233e1df070a58307b20e15219085f856b4d"
    work = (explicit if explicit is not None else pinned).resolve()
    if not all(
        (work / name).is_file()
        for name in ("selection.json", "fit_monotone_surrogate.json", "campaign.json")
    ):
        raise ValueError(
            f"The pinned C2 study needs a completed selection and monotone fit at {work}; set PC_ISLAND_SUCCESSOR_WORK if it was stored elsewhere"
        )
    cfg = _read(work / "campaign.json")
    parent = load_bundle(work / "selection.json", candidate="monotone_surrogate")
    if (
        parent["parent_schema"] != "island-fluence-v3-gadi"
        or work.name != cfg["commit"]
        or parent["training_commit"] != work.name
        or Path(cfg["study"]).resolve() != study
    ):
        raise ValueError("Pinned C2 production selection and source campaign disagree")
    return work, parent


def _fine_root(study, path_root, revision, explicit):
    if explicit:
        target = explicit.resolve()
    else:
        matches = [
            p.parent
            for p in path_root.glob("*/campaign.json")
            if _read(p).get("study") == str(study)
            and _read(p).get("directions") == 1536
            and _read(p).get("seed") == 107097
        ]
        if len(matches) > 1:
            raise ValueError(
                f"Multiple fine path archives found; set PC_SUCCESSOR_FINE_PATH. Found {matches}"
            )
        target = matches[0] if matches else path_root / revision
    old = target / "campaign.json"
    fine_revision = _read(old)["commit"] if old.exists() else revision
    return target, fine_revision


def _cases():
    for cohort, ids in (
        ("validation", data.SPLITS["validation"]),
        ("primary", data.SPLITS["blind"]),
    ):
        for seed in ids:
            for arm in data.ARMS:
                yield cohort, seed, arm, data.LATE
    yield "historical", 107097, "rising", data.LATE
    for seed in data.HISTORY_SEEDS:
        for arm in data.ARMS:
            for z in data.EPOCHS:
                yield "history", seed, arm, z


def _kind(study, work, case):
    cohort, seed, arm, z = case
    if cohort == "historical":
        return (
            "8L"
            if (study / "seed107097_z6.5_rising_path8_d1536/result.json").is_file()
            else None
        )
    if cohort == "primary":
        refs = [study / data.prior.prospective_name(seed, arm, d) for d in (384, 1536)]
    elif cohort == "validation":
        refs = [
            study / data.prior.prospective_name(seed, arm, 384),
            work / data.reference_case(seed, z, arm, 1536),
        ]
    else:
        if not all(
            (work / "original" / str(seed) / s / "ready.json").is_file()
            for s in ("fid_flat", f"fid_{arm}")
        ):
            return None
        refs = [work / data.reference_case(seed, z, arm, d) for d in (384, 1536)]
        if z not in data.ANCHORS and not any(
            (p / "result.json").exists() for p in refs
        ):
            return "8L-native"
    return "8L" if all((p / "result.json").is_file() for p in refs) else None


def _eight_name(case):
    cohort, seed, arm, z = case
    return f"{cohort}_seed{seed}_{arm}_z{z:g}.json"


def _score_receipt(output, kind, case, parent, calibration):
    dest = output / kind / _eight_name(case)
    if not dest.exists():
        return None
    doc = pilot._read(dest)
    cohort, seed, arm, z = case
    rows = doc.get("rows", [])
    if (
        (
            doc.get("cohort"),
            doc.get("redshift"),
            doc.get("periods"),
            doc.get("parent_bundle_sha256"),
            doc.get("front_calibration_sha256"),
        )
        != (cohort, z, 8, parent["bundle_sha256"], calibration)
        or len(rows) != 1
        or (rows[0]["seed"], rows[0]["arm"], rows[0]["reference_available"])
        != (seed, arm, kind == "8L")
    ):
        raise ValueError(
            f"Reused 8L result belongs to a different experiment at {dest}"
        )
    return rows[0]


def _long_receipt(output, arm, p, parent, calibration):
    dest = output / f"path{p}_{arm}.json"
    if not dest.exists():
        return None
    doc = pilot._read(dest)
    if (
        doc["periods"],
        doc["seed"],
        doc["arm"],
        doc["parent_bundle_sha256"],
        doc["front_calibration_sha256"],
    ) != (p, 107097, arm, parent["bundle_sha256"], calibration):
        raise ValueError(
            f"Reused path result belongs to a different experiment at {dest}"
        )
    return doc


def _calibration(output, parent):
    if not (output / "front.json").exists():
        return None
    from .island_front_path_model import attach

    return attach(parent, output / "front.json")["front_calibration_sha256"]


def _pbs_attributes(job, *, history=False):
    """Read the small PBS state and dependency attributes, including wrapped values."""
    result = _pbs(["qstat", "-xf" if history else "-f", job])
    if result.returncode:
        if re.search(r"Unknown Job Id|Job has finished", result.stderr, re.IGNORECASE):
            return {}
        raise RuntimeError(
            f"Cannot inspect PBS dependencies for {job}: {result.stderr.strip()}"
        )
    attrs = {}
    key = None
    for line in result.stdout.splitlines():
        field = re.match(r"^[ \t]+([\w.]+)\s+=\s*(.*)$", line)
        if field:
            key = field[1]
            attrs[key] = field[2]
        elif key and line[:1].isspace():
            attrs[key] += line.strip()
    if "job_state" not in attrs:
        raise RuntimeError(f"Missing PBS job_state for {job}")
    return attrs


def _covers_dependencies(job, attempt, deps):
    """Recover afterok edges for old submissions that did not record their parents."""
    required = set(deps)
    if "dependencies" in attempt:
        return required <= set(attempt["dependencies"])
    if required <= set(attempt.get("verified_dependencies", ())):
        return True
    attrs = _pbs_attributes(job)
    if attrs.get("job_state") in {None, "C", "F", "X"}:
        return False
    afterok = set()
    for clause in attrs.get("depend", "").split(","):
        kind, *parents = clause.split(":")
        if kind == "afterok":
            afterok.update(parent.split("@")[0] for parent in parents)
    for parent in sorted(required):
        if parent.split("@")[0] not in afterok:
            # PBS may have removed an already-satisfied dependency. Never accept
            # an absent edge to a live replacement or a failed predecessor.
            state = _pbs_attributes(parent, history=True)
            if (
                state.get("job_state") not in {"C", "F"}
                or state.get("Exit_status") != "0"
            ):
                return False
    return True


def _launch(
    repo,
    revision,
    owner,
    name,
    worker,
    env,
    deps=(),
    *,
    resources=None,
    registry="successor_jobs",
    lock_name=None,
    record_fields=None,
    check_dependencies=False,
):
    """Reconnect to a previous allocation before creating a new attempt."""
    wave = recovery.CURRENT.get()
    if wave and not wave.permit(owner, name, deps, worker):
        return recovery.PENDING
    (owner / "logs").mkdir(parents=True, exist_ok=True)
    with _lock(owner, lock_name or registry):
        file = owner / f"{registry}.json"
        jobs = _read(file) if file.exists() else {}
        attempts = jobs.setdefault(name, [])
        dep = sorted({d for d in deps if d})
        if attempts:
            previous = attempts[-1]
            prior = previous.copy()
            live = current_job(previous)
            if live and (
                not check_dependencies or _covers_dependencies(live, previous, dep)
            ):
                if check_dependencies and "dependencies" not in previous:
                    # Keep legacy entries identifiable for group-score migration.
                    previous["verified_dependencies"] = dep
                if previous != prior:
                    _save(file, jobs)
                if wave:
                    wave.record(owner, name, worker, live, previous["log"])
                return live
        tag = hashlib.sha256(f"{owner}/{name}/{len(attempts)}".encode()).hexdigest()[
            :12
        ]
        record = {
            "name": "ix" + tag,
            "log": str(owner / "logs" / f"{name}.{len(attempts) + 1}.log"),
        }
        if record_fields:
            record.update(record_fields)
        if check_dependencies:
            record["dependencies"] = dep
        attempts.append(record)
        _save(file, jobs)
        extra = ["-W", "depend=afterok:" + ":".join(dep)] if dep else []
        script = subprocess.check_output(
            ["git", "-C", repo, "show", f"{revision}:{worker}"], text=True
        )
        cmd = [
            "qsub",
            *(["-f"] if wave or name.startswith("report") or len(attempts) > 1 else []),
            *(["-l", resources] if resources else []),
            *(wave.mail_args if wave else []),
            "-N",
            record["name"],
            "-o",
            record["log"],
            *extra,
            "-v",
            ",".join(env),
        ]
        if wave:
            wave.reserve(owner, name, worker, file, record)
        proc = _pbs(cmd, env={**os.environ, **env}, cwd=repo, input=script)
        job = proc.stdout.strip()
        if proc.returncode or not JOB_ID.fullmatch(job):
            raise RuntimeError(f"qsub failed for {name}: {proc.stderr} {proc.stdout}")
        record["job_id"] = job
        _save(file, jobs)
        if wave:
            wave.record(owner, name, worker, job, record["log"])
        sys.stdout.write(f"{name} {job}\n")
        return job


def _queue(study, work, output, fine, fine_rev, coarse, revision, parent):
    repo = Path(__file__).resolve().parents[3]
    with _lock(output, "submit"):
        spec = {
            "study": str(study),
            "work": str(work),
            "fine": str(fine),
            "coarse": str(coarse),
            "revision": revision,
            "parent": parent["bundle_sha256"],
        }
        _pin(output / "campaign.json", spec)
        # Use the existing historical campaign's own locks, receipts, revision and job IDs.
        teachers.submit(repo, fine_rev, study, fine)
        jobs = _read(fine / "jobs.json") if (fine / "jobs.json").exists() else {}
        support = {}
        for arm in data.ARMS:
            for period in long.LONG:
                key = (arm, period)
                if not teachers._ready(study, fine, arm, period):
                    support[key] = [jobs[f"{arm}_{period}"][-1]["job_id"]]
                else:
                    support[key] = []
                if not teachers._ready(study, coarse, arm, period, 384):
                    env = {
                        "PC_PATH_ACTION": "single",
                        "PC_PATH_REVISION": revision,
                        "PC_PATH_OUTPUT": str(coarse),
                        "PC_PATH_STUDY": str(study),
                        "PC_PATH_ARM": arm,
                        "PC_PATH_PERIODS": str(period),
                        "PC_PATH_DIRECTIONS": "384",
                    }
                    support[key].append(
                        _launch(
                            repo,
                            revision,
                            coarse,
                            f"{arm}_{period}_d384",
                            teachers.WORKER,
                            env,
                        )
                    )
        cal = _calibration(output, parent)

        def launch(name, deps=()):
            env = {
                "PC_SUCC_OUTPUT": str(output),
                "PC_SUCC_REVISION": revision,
                "PC_SUCC_TASK": name,
                "PC_SUCC_RUNTIME": str(_read(study / "campaign.json")["parent"]),
            }
            return _launch(repo, revision, output, name, WORKER, env, deps)

        fit = None if cal else launch("fit")
        scoring = []
        for (arm, p), deps in support.items():
            if not _long_receipt(output, arm, p, parent, cal):
                scoring.append(launch(f"path_{arm}_{p}", [*deps, fit]))
        groups = set()
        for case in _cases():
            kind = _kind(study, work, case)
            if kind and not _score_receipt(output, kind, case, parent, cal):
                cohort, seed, arm, z = case
                chunk = data.EPOCHS.index(z) // 8 if cohort == "history" else 0
                key = f"{cohort}_{seed}_{arm}_{chunk}"
                groups.add(key)
        scoring.extend(launch(key, [fit]) for key in sorted(groups))
        if scoring:
            launch("report", scoring)
        else:
            report(study, work, output, parent, write=True)


def worker(output, task, threads):
    """Execute the pinned task from its immutable source checkout."""
    from . import island_front_compare as paired
    from . import island_front_path_model as front
    from .island_path_forecast import load_bundle

    cfg = _read(output / "campaign.json")
    study, work, fine, coarse = (
        Path(cfg[k]) for k in ("study", "work", "fine", "coarse")
    )
    parent = load_bundle(work / "selection.json", candidate="monotone_surrogate")
    if cfg["parent"] != parent["bundle_sha256"]:
        raise ValueError("Selection changed after submission")
    with _lock(output / "locks", task):
        cal = _calibration(output, parent)
        if task == "fit":
            if not cal:
                front.fit_gadi(
                    work / "selection.json",
                    study,
                    work,
                    output / "front.json",
                    threads=threads,
                    candidate="monotone_surrogate",
                )
            return
        if not cal:
            raise ValueError("The front has no authenticated training receipt")
        if task == "report":
            report(study, work, output, parent, write=True)
            return
        if task.startswith("path_"):
            _, arm, n = task.split("_")
            if not _long_receipt(output, arm, int(n), parent, cal):
                long.long_case(study, work, output, fine, coarse, arm, int(n), threads)
            return
        for case in _cases():
            cohort, seed, arm, z = case
            chunk = data.EPOCHS.index(z) // 8 if cohort == "history" else 0
            if task != f"{cohort}_{seed}_{arm}_{chunk}":
                continue
            kind = _kind(study, work, case)
            if kind and not _score_receipt(output, kind, case, parent, cal):
                paired.run(
                    work / "selection.json",
                    output / "front.json",
                    work,
                    output / kind,
                    cohort=cohort,
                    threads=threads,
                    repetitions=2,
                    gadi_study=study,
                    seed=seed,
                    arm=arm,
                    redshift=z,
                )


def _slope8(groups, failed):
    from .island_path_forecast_score import _contrast

    contrasts = []
    for (cohort, seed, z), pair in groups.items():
        if set(pair) != set(data.ARMS):
            continue
        measurements = {}
        for mode in ("c2", "front"):
            result = _contrast(
                pair["rising"]["methods"][mode], pair["falling"]["methods"][mode]
            )
            for k in ("volume", "mass"):
                result[k]["rising_minus_falling_pp"] = result[k].pop(
                    "dense_minus_diffuse_pp"
                )
            measurements[mode] = result
        contrasts.append(
            {"cohort": cohort, "seed": seed, "redshift": z, "models": measurements}
        )
        if not measurements["front"]["pass"]:
            failed.append({"case": f"{cohort}_{seed}_z{z:g}", "gates": ["slope"]})
    return contrasts


def _history_steps(groups):
    from .island_history_steps import changes

    results = {}
    for seed in data.HISTORY_SEEDS:
        per_method = {}
        for method in ("c2", "front"):
            records = [
                (z, arm, row["methods"][method])
                for (cohort, sid, z), pair in groups.items()
                if cohort == "history" and sid == seed
                for arm, row in pair.items()
            ]
            per_method[method] = changes(records, data.EPOCHS, data.ARMS)
        results[str(seed)] = per_method
    return results


def report(study, work, output, parent, *, write):
    """Publish lossless lists of missing evidence and every failed scientific gate."""
    cal = _calibration(output, parent)
    native_only, pending_inputs, missing, failed = [], [], [], []
    groups, times, long_rows = {}, {}, {}
    counts = {"reference_8L": 0, "native_only_8L": 0, "native_8L": 0, "long": 0}
    for case in _cases():
        cohort, seed, arm, z = case
        tag = _eight_name(case)
        kind = _kind(study, work, case)
        if not kind:
            pending_inputs.append(tag)
            continue
        row = _score_receipt(output, kind, case, parent, cal)
        if not row:
            missing.append(tag)
            continue
        counts["native_8L"] += 1
        if kind == "8L-native":
            native_only.append(tag)
            counts["native_only_8L"] += 1
        else:
            counts["reference_8L"] += 1
            groups.setdefault((cohort, seed, z), {})[arm] = row
        m = row["methods"]["front"]
        gates = dict(m.get("gates", {}))
        gates["response"] = m["response"]["pass"]
        if not all(gates.values()):
            failed.append(
                {"case": tag, "gates": [k for k, v in gates.items() if not v]}
            )
        for comparator in ("incumbent", "c2"):
            if comparator in row["methods"]:
                times.setdefault(comparator, []).append(
                    m["median_wall_seconds"]
                    / row["methods"][comparator]["median_wall_seconds"]
                )
    contrasts = _slope8(groups, failed)
    for p in long.LONG:
        pair = {}
        for arm in data.ARMS:
            row = _long_receipt(output, arm, p, parent, cal)
            if not row:
                missing.append(f"path{p}_{arm}.json")
                continue
            counts["long"] += 1
            pair[arm] = row
            m = row["methods"]["path_front"]
            gates = {**m["score"]["gates"], "response": m["response"]["pass"]}
            if not all(gates.values()):
                failed.append(
                    {
                        "case": f"path{p}_{arm}",
                        "gates": [k for k, v in gates.items() if not v],
                    }
                )
        if len(pair) == 2:
            long_rows[p] = long.contrasts(pair)
            if not long_rows[p]["path_front"]["pass"]:
                failed.append({"case": f"path{p}", "gates": ["slope"]})
    # CPU comparisons are only defined among measured native fields on this hardware.
    timing = {
        key: {"n": len(t), "median_front_to_method": median(t)}
        for key, t in times.items()
    }
    if "incumbent" in times and median(times["incumbent"]) > 1:
        failed.append({"case": "measured_warm_8L", "gates": ["speed_vs_incumbent"]})
    full = (
        not (pending_inputs or missing or native_only)
        and cal is not None
        and "incumbent" in times
    )
    result = {
        "schema": "island-front-gadi-summary-v1",
        "study": str(study),
        "c2_work": str(work),
        "output": str(output),
        "parent_bundle_sha256": parent["bundle_sha256"],
        "front_calibration_sha256": cal,
        "expected_8L_fields": sum(1 for _ in _cases()),
        "counts": counts,
        "pending_original_inputs": pending_inputs,
        "missing_scores": missing,
        "native_only_without_reference": native_only,
        "failed_front_gates": failed,
        "slope_8L": contrasts,
        "history_steps": _history_steps(groups),
        "slope_long": long_rows,
        "timing_8L": timing,
        "full_reference_coverage": full,
        "all_measured_requirements_pass": full and not failed,
    }
    if write:
        _save(output / "summary.json", data.signed(result))
    sys.stdout.write(
        f"8L fields {counts['native_8L']}/{result['expected_8L_fields']}, reference-scored {counts['reference_8L']}; matched long paths {counts['long']}/4; failed {len(failed)}. Summary {output / 'summary.json'}\n"
    )
    return result


def _unfinished(study, work, output, fine, coarse, parent):
    cal = _calibration(output, parent)
    missing = []
    for arm in data.ARMS:
        missing.extend(
            (fine / "jobs.json", f"{arm}_{p}")
            for p in teachers.path.PERIODS
            if not teachers._ready(study, fine, arm, p)
        )
        for p in long.LONG:
            if not teachers._ready(study, coarse, arm, p, 384):
                missing.append((coarse / "successor_jobs.json", f"{arm}_{p}_d384"))
            if not _long_receipt(output, arm, p, parent, cal):
                missing.append((output / "successor_jobs.json", f"path_{arm}_{p}"))
    if not cal:
        missing.append((output / "successor_jobs.json", "fit"))
    groups = set()
    for case in _cases():
        kind = _kind(study, work, case)
        if kind and not _score_receipt(output, kind, case, parent, cal):
            cohort, seed, arm, z = case
            chunk = data.EPOCHS.index(z) // 8 if cohort == "history" else 0
            groups.add(f"{cohort}_{seed}_{arm}_{chunk}")
    missing.extend((output / "successor_jobs.json", k) for k in sorted(groups))
    return missing


def _terminal(missing):
    manifests = {path: _read(path) if path.exists() else {} for path, _ in missing}
    attempts = {}
    for path, task in missing:
        records = manifests[path].get(task, [])
        if not records:
            return (
                path,
                task,
            ), f"No PBS allocation recorded for {task}; rerun submit to stage it."
        attempts[path, task] = records[-1]
    # Query the active set in one server request. Reconcile absent IDs through
    # the standard single-job qstat/qselect checks, which distinguish unknown
    # IDs from temporary PBS failures and recover a job ID after an interrupted qsub.
    ids = sorted({a["job_id"] for a in attempts.values() if a.get("job_id")})
    active = set()
    if ids:
        q = _pbs(["qstat", "-f", *ids])
        blocks = re.split(r"(?m)^Job Id:\s*(\S+)\s*$", q.stdout)
        for job, details in zip(blocks[1::2], blocks[2::2], strict=True):
            state = re.search(r"(?m)^\s*job_state\s*=\s*([A-Z])\s*$", details)
            if state and state[1] not in {"F", "C", "X"}:
                active.add(job)
    for key, attempt in attempts.items():
        if attempt.get("job_id") not in active and not current_job(attempt):
            return (
                key,
                f"Stopped successor task {key[1]}: PBS {attempt.get('job_id', attempt['name'])}, log {attempt['log']}. Inspect the log and rerun submit to resume the missing work.",
            )
    return None


def watch(study, work, output, parent):
    """Follow signed progress and surface stopped PBS tasks independently of their scientific verdict."""
    manifest = output / "campaign.json"
    if not manifest.is_file():
        raise SystemExit(
            f"No successor submission recorded at {output}; run submit first."
        )
    spec = _read(manifest)
    if (str(study), str(work), parent["bundle_sha256"]) != (
        spec["study"],
        spec["work"],
        spec["parent"],
    ):
        raise ValueError("Successor watcher received a different source campaign")
    fine, coarse = Path(spec["fine"]), Path(spec["coarse"])
    last_count = None
    transient = 0
    while True:
        missing = _unfinished(study, work, output, fine, coarse, parent)
        if not missing:
            result = report(study, work, output, parent, write=True)
            if data.read_result(output / "summary.json") != json.loads(
                json.dumps(result)
            ):
                raise ValueError(
                    "Final signed successor report differs from the measured results"
                )
            sys.stdout.write(
                f"Scoring finished; {len(result['failed_front_gates'])} failed scientific gate records, {len(result['pending_original_inputs'])} missing parent inputs, {len(result['native_only_without_reference'])} native-only fields.\n"
            )
            return
        if len(missing) != last_count:
            sys.stdout.write(
                f"Waiting on {len(missing)} outstanding PBS tasks and their signed receipts.\n"
            )
            sys.stdout.flush()
            last_count = len(missing)
        try:
            failure = _terminal(missing)
        except (RuntimeError, subprocess.TimeoutExpired) as exc:
            transient += 1
            if transient >= 3:
                raise RuntimeError(
                    "PBS status still unavailable after three checks; watch can be restarted without resubmission"
                ) from exc
            sys.stderr.write(f"PBS status temporarily unavailable: {exc}\n")
        else:
            transient = 0
            if failure and failure[0] in _unfinished(
                study, work, output, fine, coarse, parent
            ):
                raise SystemExit(failure[1])
        time.sleep(60)


def main():
    """Launch missing focal transports and native comparisons from one immutable revision."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("submit", "watch", "status", "worker"))
    for name in (
        "study",
        "work",
        "work-root",
        "output-root",
        "path-root",
        "fine",
        "output",
    ):
        cli.add_argument("--" + name, type=Path)
    cli.add_argument("--task")
    cli.add_argument("--threads", type=int, default=1)
    cli.add_argument("--revision")
    a = cli.parse_args()
    if a.action == "worker":
        worker(a.output.resolve(), a.task, a.threads)
        return
    study = a.study.resolve()
    if (
        study.name != teachers.STUDY_COMMIT
        or _read(study / "campaign.json")["commit"] != teachers.STUDY_COMMIT
    ):
        raise ValueError("The pinned 256 cMpc study archive is required")
    try:
        work, parent = _parent(study, a.work_root.resolve(), a.work)
    except FileNotFoundError as err:
        cli.exit(
            1, f"Original C2 Gadi study is incomplete: {err}. No new jobs submitted.\n"
        )
    except ValueError as err:
        cli.exit(1, f"{err}. No new jobs submitted.\n")
    output = a.output_root.resolve() / work.name / a.revision
    fine, fine_rev = _fine_root(study, a.path_root.resolve(), a.revision, a.fine)
    coarse = a.path_root.resolve() / a.revision / "matched_d384"
    if a.action == "watch":
        watch(study, work, output, parent)
    elif a.action == "submit":
        _queue(study, work, output, fine, fine_rev, coarse, a.revision, parent)
    else:
        report(study, work, output, parent, write=output.is_dir())


if __name__ == "__main__":
    main()
