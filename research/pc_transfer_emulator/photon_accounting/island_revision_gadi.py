"""Run the revised neutral-island emulator on a pinned Gadi transport archive."""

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

from . import island_study_gadi as old

STUDY_COMMIT = "d0d7e7e20048d930fa3f62317985039fce2821d8"
PBS_SCRIPT = "research/pc_transfer_emulator/photon_accounting/island_revision.pbs"


def _completed(path: Path) -> bool:
    return old._complete(path, "report")


def _manifest(study: Path, output: Path) -> dict:
    if study == output or study in output.parents or output in study.parents:
        raise ValueError("The original study and revision outputs must not overlap")
    source = json.loads((study / "campaign.json").read_text())
    if study.name != STUDY_COMMIT or source["commit"] != STUDY_COMMIT:
        raise ValueError(f"Expected original angular study {STUDY_COMMIT} at {study}")
    return {
        "commit": output.name,
        "study": str(study),
        "study_commit": STUDY_COMMIT,
        "parent": source["parent"],
    }


def _finish_parent(repo: Path, study: Path, angular: Path, output: Path) -> None:
    if study.name != STUDY_COMMIT:
        raise ValueError(f"Expected the input directory to end in {STUDY_COMMIT}")
    if _completed(study):
        return
    manifest = study / "campaign.json"
    if manifest.exists():
        angular = Path(json.loads(manifest.read_text())["angular"])
    design = old._design(study, angular)
    if not manifest.exists():
        sys.stdout.write(
            f"Starting the original 33 transports and report under {study}\n"
        )
    else:
        sys.stdout.write(f"Waiting for the original study under {study}\n")
    sys.stdout.flush()
    old._dispatch(repo, study, design, watching=True)
    job = _submit(repo, study, output)
    if job:
        sys.stdout.write(f"Queued revision report {job} for {output}\n")
        sys.stdout.flush()
    while not _completed(study):
        try:
            # Submission and workers use the original study SHA in the pinned PBS archive.
            old._watch(repo, study, design)
        except SystemExit as exc:
            if str(exc) != f"Another watch process is monitoring {study}":
                raise
            time.sleep(300)


def _submit(repo: Path, study: Path, output: Path) -> str | None:
    manifest = _manifest(study, output)
    output.mkdir(parents=True, exist_ok=True)
    with (output / "submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = output / "campaign.json"
        if path.exists() and json.loads(path.read_text()) != manifest:
            raise ValueError(f"Output already belongs to another campaign: {output}")
        _save(path, manifest)
        if _completed(output):
            return None
        path = output / "jobs.json"
        jobs = json.loads(path.read_text()) if path.exists() else []
        live = current_job(jobs[-1]) if jobs else None
        if live:
            return live
        dependency = None
        if not _completed(study):
            source_jobs = study / "jobs.json"
            sources = (
                json.loads(source_jobs.read_text()) if source_jobs.exists() else {}
            )
            history = sources.get("report", [])
            dependency = current_job(history[-1]) if history else None
            if not dependency and not _completed(study):
                raise RuntimeError(
                    "Original report is incomplete with no live report job. Run start to resume."
                )
        script = subprocess.check_output(
            ["git", "-C", repo, "show", f"{output.name}:{PBS_SCRIPT}"], text=True
        )
        token = hashlib.sha256(f"{output}/{len(jobs) + 1}".encode()).hexdigest()[:12]
        attempt = {
            "name": "ir" + token,
            "log": str(output / f"revision.{len(jobs) + 1}.log"),
            "dependency": dependency,
        }
        jobs.append(attempt)
        _save(path, jobs)
        env = {
            "PC_REVISION_OUTPUT": str(output),
            "PC_REVISION_STUDY": str(study),
            "PC_REVISION_PARENT": manifest["parent"],
        }
        argv = [
            "qsub",
            "-N",
            attempt["name"],
            "-o",
            attempt["log"],
            "-v",
            ",".join(env),
        ]
        depend_args = ["-W", f"depend=afterany:{dependency}"] if dependency else []
        run = _pbs(
            argv + depend_args, input=script, cwd=repo, env={**os.environ, **env}
        )
        if (
            run.returncode
            and dependency
            and _completed(study)
            and "Unknown Job" in run.stderr
        ):
            run = _pbs(argv, input=script, cwd=repo, env={**os.environ, **env})
        job = run.stdout.strip()
        if run.returncode or not JOB_ID.fullmatch(job):
            raise RuntimeError(f"Revision qsub failed: {run.stdout} {run.stderr}")
        attempt["job_id"] = job
        _save(path, jobs)
        return job


def _worker(study: Path, output: Path, threads: int) -> None:
    if json.loads((output / "campaign.json").read_text()) != _manifest(study, output):
        raise ValueError("Input study and worker submission differ")
    if not _completed(study):
        raise RuntimeError(f"Original report is incomplete at {study}")
    with (output / "report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not _completed(output):
            from .island_revision_report import run_report

            run_report(study, output, threads)
            if not _completed(output):
                raise RuntimeError(
                    "Revision analysis exited without its completion receipt"
                )


def _status(study: Path, output: Path) -> dict:
    path = output / "jobs.json"
    jobs = json.loads(path.read_text()) if path.is_file() else []
    complete = _completed(output)
    active = current_job(jobs[-1]) if jobs and not complete else None
    return {
        "study": str(study),
        "original_complete": _completed(study),
        "complete": complete,
        "active_job": active,
        "last_log": jobs[-1]["log"] if jobs else None,
        "report": str(output / "revision_results.md"),
    }


def main() -> None:
    """Run a single PBS reanalysis or monitor the pinned prerequisite and report."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("start", "submit", "status", "worker"))
    cli.add_argument("--study", required=True, type=Path)
    cli.add_argument("--output", type=Path)
    args = cli.parse_args()
    study = args.study.resolve()
    if args.action == "worker":
        if not args.output:
            cli.error("worker requires --output")
        _worker(study, args.output.resolve(), int(os.environ["PBS_NCPUS"]))
        return
    if args.output:
        cli.error("--output is assigned by the submitter")
    repo = Path(__file__).resolve().parents[3]
    commit = subprocess.check_output(
        ["git", "-C", repo, "rev-parse", "HEAD"], text=True
    ).strip()
    runs = Path("/g/data/qp00") / os.environ["USER"] / "21cmfast_runs"
    root = Path(
        os.getenv(
            "PC_ISLAND_REVISION_ROOT",
            study.parent.parent / "pc_island_revision_L256_v1",
        )
    )
    output = (root / commit).resolve()
    if args.action == "status":
        sys.stdout.write(json.dumps(_status(study, output), indent=2) + "\n")
        return
    if args.action == "start":
        angular = Path(
            os.environ.get(
                "PC_ISLAND_ANGULAR",
                runs / "pc_angular_checks_L256_v1" / old.COMPLETED_ANGULAR_COMMIT,
            )
        ).resolve()
        _finish_parent(repo, study, angular, output)
    if not (study / "campaign.json").is_file():
        raise SystemExit(
            f"Original study has not been submitted at {study}. Run start to initialize it."
        )
    job = _submit(repo, study, output)
    sys.stdout.write(f"Revision report: {output / 'revision_results.md'}\n")
    if job:
        sys.stdout.write(f"Revision PBS job: {job}\n")
    sys.stdout.flush()
    if args.action == "start":
        while not _completed(output):
            status = _status(study, output)
            if not status["active_job"] and not _completed(output):
                raise RuntimeError(
                    f"Revision job stopped. Inspect {status['last_log']}"
                )
            if not _completed(output):
                time.sleep(300)
        sys.stdout.write((output / "revision_results.md").read_text())


if __name__ == "__main__":
    main()
