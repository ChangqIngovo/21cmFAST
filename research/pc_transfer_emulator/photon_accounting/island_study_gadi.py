"""Submit and resume the matched L256 neutral-island convergence and emulator study."""

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

from research.pc_transfer_emulator.fesc_validation.submit import current_job
from research.pc_transfer_emulator.gadi_campaign.submit import JOB_ID, _pbs, _save

from . import island_pbs_recovery as recovery
from .angular_check import SCAN_COMMIT
from .angular_gadi import COMPLETED_ANGULAR_COMMIT
from .final_teacher_check import _read
from .island_prospective import STUDY_CASES, run_prospective
from .island_refine_worker import FOCUS_CASE, run_case
from .island_study_watch import completed_doses, queued_jobs, require_restart

PBS_SCRIPT = "research/pc_transfer_emulator/photon_accounting/island_study.pbs"


def _design(work: Path, angular: Path) -> dict:
    parent_design = json.loads((angular / "campaign.json").read_text())
    state = json.loads((angular / "summary.json").read_text())
    scan = Path(parent_design["scan"]).resolve()
    if (
        parent_design["commit"] != COMPLETED_ANGULAR_COMMIT
        or parent_design["scan_commit"] != SCAN_COMMIT
        or scan != Path(state["reference_directory"]).resolve()
        or not state["complete"]
        or state["completed"] != 6
    ):
        raise ValueError(
            f"Expected the completed historical 8L angular check at {angular}"
        )
    parent = Path(parent_design["parent"]).resolve()
    for name in (
        "compiler_path.txt",
        "python_path.txt",
        "runtime.env",
        "native_source_path.txt",
    ):
        if not (parent / name).is_file():
            raise FileNotFoundError(parent / name)
    return {
        "commit": work.name,
        "angular": str(angular),
        "matched": str(Path(parent_design["matched"]).resolve()),
        "parent": str(parent),
        "scan": str(scan),
        "cases": [FOCUS_CASE, *STUDY_CASES],
    }


def _matched_archive_exists(folder: Path) -> bool:
    """Check the files in an atomically published matched directory."""
    if not folder.exists():
        return False
    for filename in ("match.json", "native.npz", "stock_receipt.json"):
        if not (folder / filename).is_file():
            raise FileNotFoundError(folder / filename)
    return True


def _complete(work: Path, task: str) -> bool:
    if task == "report":
        summary = work / "summary.json"
        return (
            summary.is_file()
            and json.loads(summary.read_text()).get("complete") is True
        )
    # The pinned prospective worker can regenerate an absent matched directory.
    # An existing directory was published atomically and its contents are reused.
    native_missing = False
    if task in STUDY_CASES:
        seed, z, arm, order = STUDY_CASES[task]
        folder = (
            work / "prospective" / "native" / f"fid_{arm}" / f"seed{seed}" / f"z{z:g}"
        )
        native_missing = not _matched_archive_exists(folder) and order == 384
    receipt = work / task / "result.json"
    if not receipt.is_file():
        return False
    identity = _read(receipt)["identity"]
    if (identity["commit"], identity["case"]) != (work.name, task):
        raise ValueError(f"Unexpected study result at {receipt}")
    for filename in ("core.npz", "checkpoint.npz"):
        if not (receipt.parent / filename).is_file():
            raise FileNotFoundError(receipt.parent / filename)
    return not native_missing


def _dispatch(
    repo: Path, work: Path, design: dict, *, watching: bool = False, requested=None
) -> dict[str, str]:
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with (work / "submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = work / "campaign.json"
        if manifest.exists() and json.loads(manifest.read_text()) != design:
            raise ValueError(
                f"Study configuration differs from the saved manifest {manifest}"
            )
        _save(manifest, design)
        script = subprocess.check_output(
            ["git", "-C", repo, "show", f"{work.name}:{PBS_SCRIPT}"], text=True
        )
        path = work / "jobs.json"
        jobs = json.loads(path.read_text()) if path.is_file() else {}
        tasks = [
            task
            for task in [*design["cases"], "report"]
            if (requested is None or task in requested) and not _complete(work, task)
        ]
        live = {}
        wave = recovery.CURRENT.get()
        deferred = {}
        # Check every failed task before permitting any automatic resubmission.
        for task in () if wave else tasks:
            history = jobs.get(task, [])
            live[task] = current_job(history[-1]) if history else None
            if watching and history and not live[task] and not _complete(work, task):
                require_restart(work, task, history[-1])
        pending = []
        for task in tasks:
            if _complete(work, task):
                continue
            history = jobs.setdefault(task, [])
            latest = history[-1] if history else {}
            dependencies = list(pending) if task == "report" else []
            if wave and not wave.permit(work, task, dependencies, PBS_SCRIPT):
                deferred[task] = recovery.PENDING
                if task != "report":
                    pending.append(recovery.PENDING)
                continue
            job = current_job(latest) if wave else live[task]
            # A previously queued report may still depend on a failed, replaced transport.
            if job and set(dependencies).issubset(latest.get("dependencies", [])):
                if wave:
                    wave.record(work, task, PBS_SCRIPT, job, latest["log"])
                if task != "report":
                    pending.append(job)
                continue
            number = len(history) + 1
            token = hashlib.sha256(f"{work}/{task}/{number}".encode()).hexdigest()[:12]
            log = logs / f"{task}.{number}.log"
            attempt = {
                "name": "is" + token,
                "log": str(log),
                "dependencies": dependencies,
            }
            if task != "report":
                attempt["starting_dose"] = completed_doses(work, task)
            history.append(attempt)
            _save(path, jobs)
            env = {
                "PC_ISLAND_WORK": str(work),
                "PC_ISLAND_TASK": task,
                "PC_ISLAND_PARENT": design["parent"],
            }
            command = [
                "qsub",
                *(["-f", *wave.mail_args] if wave else []),
                "-N",
                attempt["name"],
                "-o",
                str(log),
                "-v",
                ",".join(env),
            ]
            if dependencies:
                command.extend(["-W", "depend=afterany:" + ":".join(dependencies)])
            if wave:
                wave.reserve(work, task, PBS_SCRIPT, path, attempt)
            run = _pbs(command, cwd=repo, env={**os.environ, **env}, input=script)
            job = run.stdout.strip()
            if run.returncode or not JOB_ID.fullmatch(job):
                raise RuntimeError(f"qsub failed for {task}: {run.stdout} {run.stderr}")
            attempt["job_id"] = job
            _save(path, jobs)
            if wave:
                wave.record(work, task, PBS_SCRIPT, job, attempt["log"])
            if task != "report":
                pending.append(job)
            sys.stdout.write(f"{task} {job}\n")
            sys.stdout.flush()
        _save(path, jobs)
        return {
            task: deferred[task] if task in deferred else jobs[task][-1]["job_id"]
            for task in tasks
            if not _complete(work, task)
        }


def schedule_original_cases(
    repo: Path, study: Path, angular: Path, runtime: Path, *, requested=None
) -> dict[str, str]:
    """Queue missing transports and return the outstanding PBS IDs by case name."""
    from .island_revision_gadi import STUDY_COMMIT

    if study.name != STUDY_COMMIT:
        raise ValueError(f"Expected the original L256 study at {STUDY_COMMIT}")
    manifest = study / "campaign.json"
    if manifest.is_file():
        previous = json.loads(manifest.read_text())
        if previous["commit"] != study.name or Path(previous["parent"]) != runtime:
            raise ValueError("Original study revision or runtime differs")
        if requested is not None:
            if not set(requested).issubset(previous["cases"]):
                raise ValueError("Unknown original input requested")
            if not requested:
                return {}
        elif _complete(study, "report") and all(
            _complete(study, case) for case in previous["cases"]
        ):
            return {}
        angular = Path(previous["angular"])
    design = _design(study, angular)
    if Path(design["parent"]) != runtime:
        raise ValueError("Angular study uses a different runtime")
    if requested is None:
        return _dispatch(repo, study, design)
    return _dispatch(repo, study, design, requested=requested)


def schedule_original(
    repo: Path, study: Path, angular: Path, runtime: Path
) -> list[str]:
    """Queue missing original-study workers and return the report dependency."""
    jobs = schedule_original_cases(repo, study, angular, runtime)
    return [jobs["report"]] if "report" in jobs else list(jobs.values())


def _watch(repo: Path, work: Path, design: dict) -> None:
    work.mkdir(parents=True, exist_ok=True)
    with (work / "watch.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            raise SystemExit(f"Another watch process is monitoring {work}") from None
        _dispatch(repo, work, design, watching=True)
        while not _complete(work, "report"):
            time.sleep(300)
            if _complete(work, "report"):
                break
            pending = [c for c in design["cases"] if not _complete(work, c)]
            histories = json.loads((work / "jobs.json").read_text())
            active = queued_jobs()
            sys.stdout.write(
                f"Completed transports: {len(design['cases']) - len(pending)}/{len(design['cases'])}\n"
            )
            sys.stdout.flush()
            for task in [*pending, "report"]:
                history = histories.get(task, [])
                job = history[-1].get("job_id") if history else None
                if not job or job.split(".", 1)[0] not in active:
                    _dispatch(repo, work, design, watching=True)
                    break
    sys.stdout.write(f"Completed study: {work / 'summary.json'}\n")


def _worker(work: Path, task: str, threads: int) -> None:
    design = json.loads((work / "campaign.json").read_text())
    if design["commit"] != work.name or design["cases"] != [FOCUS_CASE, *STUDY_CASES]:
        raise ValueError("Study worker and submitted revision or case list differ")
    if task == "report":
        missing = [case for case in design["cases"] if not _complete(work, case)]
        if missing:
            raise SystemExit(
                f"Pending transport cases: {', '.join(missing)}. Inspect logs and repeat submit to resume."
            )
        from .island_study_report import run_study_report

        with (work / "final_report.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not _complete(work, task):
                run_study_report(work, Path(design["angular"]))
        return
    if task == FOCUS_CASE:
        from .island_convergence import write_convergence

        run_case(work, Path(design["matched"]), task, threads)
        write_convergence(work, Path(design["angular"]), [FOCUS_CASE])
    elif task in STUDY_CASES:
        run_prospective(work, task, threads)
    else:
        raise ValueError(f"Unexpected task {task}")


def _status(work: Path) -> None:
    manifest = work / "campaign.json"
    if not manifest.is_file():
        raise SystemExit(f"No submitted island study at {work}")
    cases = json.loads(manifest.read_text())["cases"]
    path = work / "jobs.json"
    histories = json.loads(path.read_text()) if path.is_file() else {}
    results = {}
    for task in [*cases, "report"]:
        if _complete(work, task):
            results[task] = "complete"
            continue
        attempts = histories.get(task)
        if attempts:
            attempt = attempts[-1]
            results[task] = current_job(attempt) or f"stopped; log: {attempt['log']}"
        else:
            results[task] = "awaiting submission"
    sys.stdout.write(
        json.dumps(
            {
                "work_directory": str(work),
                "complete": results["report"] == "complete",
                "completed_transports": sum(results[c] == "complete" for c in cases),
                "expected_transports": len(cases),
                "tasks": results,
                "summary": str(work / "summary.json"),
            },
            indent=2,
        )
        + "\n"
    )


def main() -> None:
    """Run PBS workers or submit and inspect the versioned campaign."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("submit", "status", "watch", "worker"))
    cli.add_argument("--work", type=Path)
    cli.add_argument("--task")
    cli.add_argument("--threads", type=int)
    args = cli.parse_args()
    if args.action == "worker":
        if not args.work or not args.task or not args.threads or args.threads < 1:
            cli.error("worker needs --work, --task and positive --threads")
        _worker(args.work.resolve(), args.task, args.threads)
        return
    repo = Path(__file__).resolve().parents[3]
    commit = subprocess.check_output(
        ["git", "-C", repo, "rev-parse", "HEAD"], text=True
    ).strip()
    runs = Path("/g/data/qp00") / os.environ["USER"] / "21cmfast_runs"
    root = Path(os.getenv("PC_ISLAND_ROOT", runs / "pc_island_study_L256_v1"))
    work = (args.work or root / commit).resolve()
    if args.action == "status":
        _status(work)
        return
    if args.work:
        cli.error("--work selects an existing run for status")
    angular = Path(
        os.getenv(
            "PC_ISLAND_ANGULAR",
            runs / "pc_angular_checks_L256_v1" / COMPLETED_ANGULAR_COMMIT,
        )
    ).resolve()
    sys.stdout.write(
        f"Study directory: {work}\nFinal report: {work / 'summary.json'}\n"
    )
    sys.stdout.flush()
    design = _design(work, angular)
    if args.action == "watch":
        _watch(repo, work, design)
    else:
        _dispatch(repo, work, design)


if __name__ == "__main__":
    main()
