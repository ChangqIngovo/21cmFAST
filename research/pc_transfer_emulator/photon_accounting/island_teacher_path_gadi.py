"""Submit the six focal Gadi teacher path checks and publish their paired report."""

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
from itertools import product
from pathlib import Path

import numpy as np

from research.pc_transfer_emulator.fesc_validation.submit import current_job
from research.pc_transfer_emulator.gadi_campaign.submit import JOB_ID, _pbs, _save

from . import island_teacher_path_audit as path
from .island_revision_gadi import STUDY_COMMIT
from .path_scan_report import _record

WORKER = "research/pc_transfer_emulator/photon_accounting/island_teacher_path_audit.pbs"
CASES = tuple(product(path.teacher.SLOPES, path.PERIODS))


def _focal_identity(ident, arm, period, directions=path.ORDER):
    required = {
        "cohort": "historical",
        "seed": 107097,
        "arm": arm,
        "z": path.Z,
        "periods": period,
        "directions": directions,
        "doses": path.DOSES,
    }
    return all(ident.get(k) == v for k, v in required.items())


def _ready(study, output, arm, period, directions=path.ORDER):
    case = path.case_dir(output, "historical", arm, period, directions)
    checkpoint = case / "checkpoint.npz"
    if (case / "result.json").is_file():
        record = path.receipt.read_result(case / "result.json")
        if (
            not _focal_identity(record["identity"], arm, period, directions)
            or not checkpoint.is_file()
        ):
            raise ValueError(f"Invalid completed focal field at {case}")
        return True
    if checkpoint.is_file():
        with np.load(checkpoint, allow_pickle=False) as archive:
            state = json.loads(str(archive["state"]))
            if state["completed"] == path.DOSES:
                ions = archive["ions"]
                if (
                    ions.dtype != np.float64
                    or not np.isfinite(ions).all()
                    or path.teacher._digest(ions) != state["ions_sha256"]
                ):
                    raise ValueError(f"Changed final ionized field at {checkpoint}")
        seal = state.pop("checksum")
        if (
            seal != path.teacher._checksum(state)
            or not _focal_identity(state["identity"], arm, period, directions)
            or not 0 <= state["completed"] <= path.DOSES
        ):
            raise ValueError(f"Invalid focal dose checkpoint at {checkpoint}")
        if state["completed"] == path.DOSES:
            return True
    archived = study / f"seed107097_z{path.Z:g}_{arm}_path8_d{path.ORDER}"
    if period == 8 and (archived / "result.json").is_file():
        _record((107097, path.Z, arm, 8), archived, directions=path.ORDER)
        if not (archived / "checkpoint.npz").is_file():
            raise FileNotFoundError(archived / "checkpoint.npz")
        return True
    return False


def _completed(study, output):
    parent = json.loads((study / "campaign.json").read_text())
    if study.name != STUDY_COMMIT or parent["commit"] != STUDY_COMMIT:
        raise ValueError("Expected the completed archival input study")
    return [c for c in CASES if _ready(study, output, *c)]


def finish(study, output):
    """Publish once after every paired historical field has a signed completion receipt."""
    if len(_completed(study, output)) != len(CASES):
        return
    result = output / "historical" / "path_stability.json"
    with (output / "summary.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if result.exists():
            path.receipt.read_result(result)
        else:
            path.report("historical", study, output)


def submit(repo, revision, study, output, *, cases=CASES):
    """Reuse archival and completed fields, reconnect active attempts, and resume missing cases."""
    if not cases or set(cases) - set(CASES):
        raise ValueError("Unregistered historical teacher subset")
    (output / "logs").mkdir(parents=True, exist_ok=True)
    with (output / "submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = output / "campaign.json"
        design = {
            "commit": revision,
            "study": str(study),
            "seed": 107097,
            "redshift": path.Z,
            "periods": list(path.PERIODS),
            "directions": path.ORDER,
            "doses": path.DOSES,
        }
        if manifest.exists() and json.loads(manifest.read_text()) != design:
            raise ValueError(
                "This output belongs to another revision or source archive"
            )
        _save(manifest, design)
        complete = _completed(study, output)
        remaining = [
            (f"{a}_{p}", {"PC_PATH_ARM": a, "PC_PATH_PERIODS": str(p)})
            for a, p in cases
            if (a, p) not in complete
        ]
        jobs_file = output / "jobs.json"
        jobs = json.loads(jobs_file.read_text()) if jobs_file.exists() else {}
        summary = output / "historical" / "path_stability.json"
        if not remaining and set(cases) == set(CASES):
            if summary.exists():
                path.receipt.read_result(summary)
            elif not any(
                current_job(hist[-1])
                for key, hist in jobs.items()
                if key != "report" and hist
            ):
                remaining = [("report", {"PC_PATH_ACTION": "report"})]
        script = subprocess.check_output(
            ["git", "-C", repo, "show", f"{revision}:{WORKER}"], text=True
        )
        for task, variables in remaining:
            history = jobs.setdefault(task, [])
            live = current_job(history[-1]) if history else None
            if live:
                sys.stdout.write(f"{task}: active {live}\n")
                continue
            tag = hashlib.sha256(
                f"{output}/{task}/{len(history)}".encode()
            ).hexdigest()[:12]
            attempt = {
                "name": "tp" + tag,
                "log": str(output / "logs" / f"{task}.{len(history) + 1}.log"),
            }
            history.append(attempt)
            _save(jobs_file, jobs)
            env = {
                "PC_PATH_REVISION": revision,
                "PC_PATH_STUDY": str(study),
                "PC_PATH_OUTPUT": str(output),
                "PC_PATH_ACTION": "run",
                **variables,
            }
            proc = _pbs(
                [
                    "qsub",
                    "-N",
                    attempt["name"],
                    "-o",
                    attempt["log"],
                    "-v",
                    ",".join(env),
                ],
                env={**os.environ, **env},
                cwd=repo,
                input=script,
            )
            job = proc.stdout.strip()
            if proc.returncode or not JOB_ID.fullmatch(job):
                raise RuntimeError(
                    f"qsub failed for {task}: {proc.stderr} {proc.stdout}"
                )
            attempt["job_id"] = job
            _save(jobs_file, jobs)
            sys.stdout.write(f"{task}: submitted {job}\n")
        sys.stdout.write(
            f"Focal fields ready {len(complete)}/{len(CASES)}. Summary {summary}\n"
        )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("submit", "finish", "status"))
    cli.add_argument("--study", required=True, type=Path)
    cli.add_argument("--output", required=True, type=Path)
    cli.add_argument("--revision")
    args = cli.parse_args()
    study, output = args.study.resolve(), args.output.resolve()
    if args.action == "finish":
        finish(study, output)
    elif args.action == "status":
        complete = _completed(study, output)
        sys.stdout.write(
            f"{len(complete)}/{len(CASES)} ready: {complete}\nSummary {output / 'historical/path_stability.json'}\n"
        )
        summary = output / "historical" / "path_stability.json"
        if summary.exists():
            path.print_comparisons(path.receipt.read_result(summary))
    elif args.revision:
        submit(Path(__file__).resolve().parents[3], args.revision, study, output)
    else:
        cli.error("Submission requires --revision")
