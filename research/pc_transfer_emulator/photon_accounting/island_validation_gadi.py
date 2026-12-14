"""Run the frozen photon-accounting matrix in independent Gadi allocations.

Submission and status use only the standard library and small manifests.
Only the worker imports the solver, emulator, evaluation and report modules.
"""

import argparse
import fcntl
import getpass
import json
import os
import re
import subprocess
import sys
import time
import traceback
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

from research.pc_transfer_emulator.gadi_campaign.submit import (
    JOB_ID,
    _live,
    _pbs,
    _save,
)

from . import island_validation_data as data
from . import island_validation_panel as panel

BRANCH = "research/pc-photon-accounting"
SCRIPT = "research/pc_transfer_emulator/photon_accounting/validation_gadi.pbs"
FAMILY = "pc_bridge_validation_L256_v1"


def _log(*values: object) -> None:
    sys.stdout.write(" ".join(map(str, values)) + "\n")
    sys.stdout.flush()


def _design(runs: Path, revision: str) -> dict:
    priority = (6.5, 6.4, 20.0, 3.0, 7.0, 10.0, 6.275)
    epochs = tuple(dict.fromkeys((*priority, *data.EPOCHS)))
    physical = {f"L256_{seed}_z{z:g}": [seed, z] for z in epochs for seed in data.SEEDS}
    first, rest = list(physical)[:3], list(physical)[3:]
    cases = [*first, *panel.tasks(), *rest]
    if (
        set(epochs) != set(data.EPOCHS)
        or len(physical) != 144
        or len(set(cases)) != len(cases)
        or any(not re.fullmatch(r"[a-zA-Z0-9_.]+", k) for k in cases)
    ):
        raise ValueError("Unexpected validation matrix")
    return dict(
        schema=1, revision=revision, cases=cases, physical=physical, **data.design(runs)
    )


@contextmanager
def _lock(path: Path, *, wait: bool = True) -> Iterator[bool]:
    with path.open("a") as stream:
        try:
            fcntl.flock(stream, fcntl.LOCK_EX | (0 if wait else fcntl.LOCK_NB))
        except BlockingIOError:
            yield False
        else:
            yield True


def _init(work: Path, plan: dict) -> None:
    for directory in (
        "results",
        "logs",
        "locks",
        "failures",
        "receipts",
        "predictions",
    ):
        (work / directory).mkdir(exist_ok=True, parents=True)
    with _lock(work / "locks" / "submit"):
        manifest = work / "campaign.json"
        if manifest.exists():
            if json.loads(manifest.read_text()) != plan:
                raise ValueError("Campaign configuration has changed")
        else:
            _save(manifest, plan)


def _user() -> str:
    return os.getenv("USER") or getpass.getuser()


def _lookup(name: str) -> str | None:
    """Distinguish a successful empty PBS selection from a failed query."""
    check = _pbs(["qselect", "-u", _user(), "-N", name])
    job = check.stdout.strip()
    if check.returncode or check.stderr.strip() or (job and not JOB_ID.fullmatch(job)):
        raise RuntimeError(
            f"Uncertain qselect result for {name} (exit {check.returncode}): "
            f"stdout={job!r} stderr={check.stderr.strip()!r}. No replacement submitted."
        )
    return job or None


def _reconcile(record: dict, *, retry: bool) -> str | None:
    if "job_id" in record:
        return record["job_id"]
    name = record["name"]
    if record.get("error"):
        _log(f"Previous qsub diagnostic for {name}: {record['error']}")
    job = _lookup(name)
    if not job and retry:
        # Allow for propagation of an interrupted qsub. Keep the same
        # campaign lock until the replacement attempt is persisted.
        time.sleep(5)
        job = _lookup(name)
        if not job:
            record.update(
                ended=True,
                recovery="absent from two successful qselect queries",
                checked_at=time.time(),
            )
            _log(
                f"No active PBS job named {name} on either check. Saved the old attempt."
            )
            return None
    if not job:
        raise RuntimeError(
            f"Submission uncertain for {name}. No matching active job. "
            "Use retry on this campaign to verify absence before replacing it."
        )
    record["job_id"] = job
    return job


def _submitted_id(stdout: str) -> str | None:
    """Accept a unique standalone PBS ID even when qsub also prints a notice."""
    answer = stdout.strip()
    if JOB_ID.fullmatch(answer):
        return answer
    ids = [s.strip() for s in answer.splitlines() if JOB_ID.fullmatch(s.strip())]
    return ids[0] if len(ids) == 1 and "." in ids[0] else None


def _submit_one(
    work: Path, plan: dict, script: str, record: dict, history: dict
) -> str:
    """Persist a missing reply before attempting a name-based lookup."""
    name = record["name"]
    path = work / "jobs.json"
    env = {
        "PC_VALIDATION_WORK": str(work),
        "PC_VALIDATION_PARENT": plan["parent"],
        "PC_VALIDATION_NAME": name,
    }
    try:
        p = _pbs(
            [
                "qsub",
                "-P",
                "qp00",
                "-m",
                "n",
                "-N",
                name,
                "-o",
                record["log"],
                "-v",
                ",".join(env),
            ],
            input=script,
            env={**os.environ, **env},
        )
    except subprocess.TimeoutExpired as exc:
        record["error"] = str(exc)
        _save(path, history)
        job_id = _lookup(name)
        if not job_id:
            raise
    else:
        job_id = _submitted_id(p.stdout)
        if p.returncode or not job_id:
            record["error"] = (
                f"exit {p.returncode}, stdout={p.stdout.strip()!r}, stderr={p.stderr.strip()!r}"
            )
            _save(path, history)
            if p.returncode or not (job_id := _lookup(name)):
                raise RuntimeError(
                    f"qsub rejected or uncertain for {name}: {record['error']}. Check the cause before retry."
                )
    if "error" in record:
        record["recovered_reply"] = record.pop("error")
    return job_id


def _dispatch(
    work: Path, plan: dict, lanes: int, script: str, *, retry: bool = False
) -> int:
    if not 1 <= lanes <= 16 or any(c in str(work) + plan["parent"] for c in ",\n "):
        raise ValueError("Use 1 to 16 lanes and plain Gadi paths")
    path = work / "jobs.json"
    with _lock(work / "locks" / "submit"):
        history = json.loads(path.read_text()) if path.is_file() else {"attempts": []}
        jobs = history["attempts"]
        live = []
        missing = []
        for record in jobs:
            if record.get("ended"):
                continue
            job = _reconcile(record, retry=retry)
            if job is None:
                continue
            if _live(job):
                live.append(job)
            elif (work / "receipts" / (record["name"] + ".json")).exists():
                record["ended"] = True
            else:
                missing.append(record)
        _save(path, history)
        failures = list((work / "failures").glob("*.json"))
        if retry:
            if live and (missing or failures):
                raise RuntimeError("Wait for all workers to exit before retry")
            for marker in failures:
                marker.rename(
                    work / "logs" / f"{marker.stem}.{uuid.uuid4().hex}.failed.json"
                )
            for record in missing:
                record.update(ended=True, interrupted=True)
            _save(path, history)
        elif failures:
            raise RuntimeError(
                f"Worker failures in {work}/failures. See logs before retry."
            )
        elif missing:
            raise RuntimeError(
                f"PBS ended without worker receipt for {missing}. Inspect logs before retry."
            )
        remaining = sum(
            not (work / "results" / (k + ".json")).is_file() for k in plan["cases"]
        )
        # A report writer can die after the very last atomic result. Allow
        # explicit recovery by a single compute worker, even with no cases left.
        if (
            retry
            and not remaining
            and not live
            and (missing or failures or not (work / "summary.json").is_file())
        ):
            remaining = 1
        for _ in range(len(live), min(lanes, remaining)):
            name = "pv" + uuid.uuid4().hex[:12]
            record = {
                "name": name,
                "log": str(work / "logs" / (name + ".log")),
                "started_at": time.time(),
            }
            jobs.append(record)
            _save(path, history)
            record["job_id"] = _submit_one(work, plan, script, record, history)
            live.append(record["job_id"])
            _save(path, history)
            _log(f"Submitted {live[-1]}  {name}")
        return len(live)


def _execute(work: Path, plan: dict, case: str, threads: int) -> dict:
    if case in plan["physical"]:
        from .island_validation_worker import physical_pair

        return physical_pair(work, plan, case, threads)
    return panel.run(case, work, threads)


def _publish(work: Path, plan: dict) -> None:
    from .island_validation_report import write

    with _lock(work / "locks" / "report"):
        write(work, plan)


def _progress(work: Path, plan: dict, case: str) -> dict:
    """Use checkpoint metadata only to catch walltime stops with no advance."""
    if case in plan["physical"]:
        seed, z = plan["physical"][case]
        base = work / "native_reference" / work.name
        files = list(base.glob(f"seed{seed}_z{z:g}_*/checkpoint.npz"))
        files.extend((work / "predictions").glob(case + "_*.npz"))
    else:
        files = (work / "synthetic_references" / case).glob("*/*/checkpoint.npz")
    return {str(path): path.stat().st_mtime_ns for path in files}


def _worker(work: Path, plan: dict, name: str, threads: int) -> None:
    deadline = float(os.environ.get("PC_VALIDATION_STOP", "inf"))
    finished = []
    for case in plan["cases"]:
        if time.time() >= deadline or any((work / "failures").glob("*.json")):
            break
        target = work / "results" / (case + ".json")
        if target.exists():
            continue
        with _lock(work / "locks" / case, wait=False) as acquired:
            if not acquired or target.exists():
                continue
            _log(f"{name} starting {case}")
            before = _progress(work, plan, case)
            started = time.time()
            try:
                row = _execute(work, plan, case, threads)
                row.update(
                    case=case,
                    revision=plan["revision"],
                    worker=name,
                    wall_seconds=time.time() - started,
                )
                json.dumps(row, allow_nan=False)
                _save(target, row)
            except Exception as exc:
                if (
                    isinstance(exc, TimeoutError)
                    and time.time() >= deadline
                    and (finished or _progress(work, plan, case) != before)
                ):
                    _log(f"Resumable walltime stop at {case}")
                    break
                _save(
                    work / "failures" / (case + ".json"),
                    {"case": case, "worker": name, "traceback": traceback.format_exc()},
                )
                _publish(work, plan)
                raise
            finished.append(case)
            _log(f"{name} completed {case}")
        # Coalesce refreshes when several lanes publish together.
        summary = work / "summary.json"
        if not summary.is_file() or time.time() - summary.stat().st_mtime > 300:
            _publish(work, plan)
    _publish(work, plan)
    _save(work / "receipts" / (name + ".json"), {"worker": name, "completed": finished})


def _status(work: Path, plan: dict, *, verbose: bool = True) -> None:
    n = sum((work / "results" / (k + ".json")).exists() for k in plan["cases"])
    failures = sorted(p.stem for p in (work / "failures").glob("*.json"))
    _log(f"{work}\n{n}/{len(plan['cases'])} pairs complete. Failed tasks: {failures}")
    if verbose:
        if (work / "jobs.json").is_file():
            for job in json.loads((work / "jobs.json").read_text())["attempts"]:
                if not job.get("ended"):
                    _log(job["name"], job.get("job_id", "unknown"), job["log"])
                    if job.get("error"):
                        _log(job["error"])
        if (work / "overview.txt").is_file():
            _log((work / "overview.txt").read_text())


def _git(*args: str) -> str:
    return subprocess.check_output(["git", *args], text=True).strip()


def _runs() -> Path:
    return Path("/g/data/qp00") / _user() / "21cmfast_runs"


def main() -> None:
    """Submit, supervise, resume or inspect one revision-pinned campaign."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "action", choices=("run", "submit", "status", "retry", "worker", "plan")
    )
    cli.add_argument("--lanes", type=int, default=8)
    cli.add_argument("--work", type=Path)
    args = cli.parse_args()
    if args.action == "worker":
        if not os.environ.get("PBS_JOBID"):
            raise RuntimeError("Run the validation worker through PBS only")
        work = Path(os.environ["PC_VALIDATION_WORK"])
        plan = json.loads((work / "campaign.json").read_text())
        if (
            work.name != plan["revision"]
            or plan["parent"] != os.environ["PC_VALIDATION_PARENT"]
        ):
            raise ValueError("Incorrect PBS snapshot")
        _worker(
            work, plan, os.environ["PC_VALIDATION_NAME"], int(os.environ["PBS_NCPUS"])
        )
        return
    revision = _git("rev-parse", "HEAD")
    runs = _runs()
    work = (args.work or runs / FAMILY / revision).resolve()
    if args.action == "status":
        _status(work, json.loads((work / "campaign.json").read_text()))
        return
    if _git("branch", "--show-current") != BRANCH or _git(
        "status",
        "--porcelain",
        "--untracked-files=no",
        "--",
        "research",
        "tools/validate_lagrangian_slope.py",
    ):
        raise ValueError(
            f"Submit from a clean {BRANCH} checkout at the intended revision"
        )
    if args.work:
        if (
            work.parent != (runs / FAMILY).resolve()
            or not re.fullmatch(r"[0-9a-f]{40}", work.name)
            or not (work / "campaign.json").is_file()
        ):
            raise ValueError(
                f"Expected an existing validation campaign under {runs / FAMILY}"
            )
        _git("merge-base", "--is-ancestor", work.name, revision)
        revision = work.name
    plan = _design(runs, revision)
    if args.work and plan != json.loads((work / "campaign.json").read_text()):
        raise ValueError(f"Existing campaign differs from the pinned design at {work}")
    _log(
        f"288 physical fields, {len(plan['cases']) - 144} synthetic pairs. Output: {work}"
    )
    if args.action == "plan":
        return
    _init(work, plan)
    script = _git("show", f"{revision}:{SCRIPT}") + "\n"
    retry = args.action == "retry"
    while True:
        active = _dispatch(work, plan, args.lanes, script, retry=retry)
        retry = False
        _status(work, plan, verbose=not active)
        if not active or args.action == "submit":
            break
        _log(f"{active} queued/running. Checking in 180 s.")
        time.sleep(180)


if __name__ == "__main__":
    main()
