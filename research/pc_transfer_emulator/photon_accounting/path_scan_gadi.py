"""Submit all new path lengths, resume unfinished cases and report the L256 scan."""

import argparse
import fcntl
import hashlib
import importlib.util
import json
import os
import subprocess
import sys
from collections.abc import Iterable
from pathlib import Path

from research.pc_transfer_emulator.fesc_validation.submit import current_job
from research.pc_transfer_emulator.gadi_campaign.submit import JOB_ID, _pbs, _save

from .final_teacher_check import _read
from .path_scan import NEW_CASES, PERIODS, case_folders, run_case
from .path_scan_report import _record, write_report

SCRIPT = "research/pc_transfer_emulator/photon_accounting/path_scan.pbs"
BASE_COMMIT = "66d64f04140e27af5df86b3fb7f37f3ccf2b6fe4"


def _preflight(work: Path, base: Path) -> dict:
    campaign = json.loads((base / "campaign.json").read_text())
    summary = json.loads((base / "summary.json").read_text())
    if (
        campaign["commit"] != BASE_COMMIT
        or not summary["complete"]
        or summary["completed"] != 48
    ):
        raise ValueError(
            f"Expected the completed 48-case teacher-check archive at {base}"
        )
    parent = Path(campaign["parent"]).resolve()
    matched = Path(campaign["matched"]).resolve()
    for name in (
        "runtime.env",
        "python_path.txt",
        "native_source_path.txt",
        "compiler_path.txt",
    ):
        if not (parent / name).is_file():
            raise FileNotFoundError(parent / name)
    for key, folder in case_folders(work, base).items():
        seed, z, slope, length = key
        if length > 2:
            continue
        record = _record(key, folder)
        if record["identity"]["commit"] != BASE_COMMIT:
            raise ValueError(f"Wrong archived revision at {folder}")
        if length == 1:
            native = matched / "native" / f"fid_{slope}" / f"seed{seed}" / f"z{z:g}"
            for name in ("native.npz", "match.json", "stock_receipt.json"):
                if not (native / name).is_file():
                    raise FileNotFoundError(native / name)
    return {
        "commit": work.name,
        "base": str(base),
        "archive_commit": BASE_COMMIT,
        "matched": str(matched),
        "parent": str(parent),
        "periods": list(PERIODS),
    }


def _show_report(work: Path, base: Path, only_if_ready: bool = False) -> None:
    folders = case_folders(work, base)
    if only_if_ready and not all(
        (folder / "result.json").is_file() for folder in folders.values()
    ):
        return
    with (work / "report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        # Multiple workers may finish together. Only one publishes the final tables.
        summary = work / "summary.json"
        if (
            only_if_ready
            and summary.is_file()
            and json.loads(summary.read_text())["complete"]
        ):
            return
        result = write_report(work, PERIODS, folders)
    keys = (
        "work_directory",
        "completed",
        "expected",
        "complete",
        "terminal_stability_passed",
        "primary_fractional_power_tolerance",
    )
    sys.stdout.write(
        json.dumps({key: result[key] for key in keys if key in result}, indent=2) + "\n"
    )


def _dispatch_cases(
    repo: Path, work: Path, design: dict, cases: Iterable[str], driver: str
) -> None:
    """Submit outstanding cases to the archived worker under a single lock."""
    logs = work / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    with (work / "submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = work / "campaign.json"
        if manifest.is_file() and json.loads(manifest.read_text()) != design:
            raise ValueError(f"Scan inputs differ from {manifest}")
        _save(manifest, design)
        script = subprocess.check_output(
            ["git", "-C", repo, "show", f"{work.name}:{SCRIPT}"], text=True
        )
        path = work / "jobs.json"
        jobs = json.loads(path.read_text()) if path.is_file() else {}
        for case in cases:
            receipt = work / case / "result.json"
            if receipt.is_file():
                _read(receipt)
                continue
            history = jobs.setdefault(case, [])
            if history and current_job(history[-1]):
                continue
            token = hashlib.sha256(
                f"{work}/{case}/{len(history)}".encode()
            ).hexdigest()[:12]
            log = logs / f"{case}.{len(history) + 1}.log"
            attempt = {"name": "ps" + token, "log": str(log)}
            history.append(attempt)
            _save(path, jobs)
            env = {
                "PC_PATH_DRIVER": driver,
                "PC_PATH_CASE": case,
                "PC_PATH_WORK": str(work),
                "PC_PATH_PARENT": design["parent"],
            }
            got = _pbs(
                ["qsub", "-N", attempt["name"], "-o", str(log), "-v", ",".join(env)],
                input=script,
                cwd=repo,
                env={**os.environ, **env},
            )
            job = got.stdout.strip()
            if got.returncode or not JOB_ID.fullmatch(job):
                raise RuntimeError(f"qsub failed for {case}: {got.stdout} {got.stderr}")
            attempt["job_id"] = job
            _save(path, jobs)
            sys.stdout.write(f"{case} {job}\n")
            sys.stdout.flush()
        _save(path, jobs)


def _submit(repo: Path, work: Path, base: Path) -> None:
    _dispatch_cases(repo, work, _preflight(work, base), NEW_CASES, "path_scan_gadi")
    _show_report(work, base)


def main() -> None:
    """Submit, resume or inspect path-length cases using the archived Gadi runtime."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("submit", "status", "plot", "worker"))
    cli.add_argument("--work", type=Path)
    cli.add_argument("--case", choices=NEW_CASES)
    cli.add_argument("--threads", type=int, default=1)
    args = cli.parse_args()
    if args.action == "worker":
        if not (args.work and args.case and args.threads > 0):
            cli.error("worker requires --work, --case and positive --threads")
        design = json.loads((args.work / "campaign.json").read_text())
        if design["commit"] != args.work.name or design["periods"] != list(PERIODS):
            raise ValueError("Worker revision or path lengths differ from submission")
        base = Path(design["base"])
        run_case(args.work, base, Path(design["matched"]), args.case, args.threads)
        _show_report(args.work, base, only_if_ready=True)
        return

    repo = Path(__file__).resolve().parents[3]
    commit = subprocess.check_output(
        ["git", "-C", repo, "rev-parse", "HEAD"], text=True
    ).strip()
    runs = Path("/g/data/qp00") / os.environ["USER"] / "21cmfast_runs"
    work = (
        Path(os.getenv("PC_PATH_ROOT", runs / "pc_path_scan_L256_v1")).resolve()
        / commit
    )
    base = Path(
        os.getenv(
            "PC_PATH_BASE", runs / "pc_final_teacher_checks_L256_v1" / BASE_COMMIT
        )
    ).resolve()
    if args.action == "submit":
        if args.work is not None:
            cli.error("--work selects an existing run for status or plot")
        _submit(repo, work, base)
    else:
        if args.work is not None:
            work = args.work.resolve()
        manifest = work / "campaign.json"
        if not manifest.is_file():
            cli.exit(1, f"No submitted path scan at {work}\n")
        base = Path(json.loads(manifest.read_text())["base"])
        if args.action == "plot":
            summary = work / "summary.json"
            if not summary.is_file() or not json.loads(summary.read_text())["complete"]:
                cli.exit(1, f"Path scan is still incomplete at {work}\n")
            if importlib.util.find_spec("matplotlib") is None:
                script = Path(__file__).with_name("path_scan_plot.py")
                cli.exit(
                    1,
                    f"The archived Python environment lacks matplotlib. "
                    f"Using a Python environment with NumPy and matplotlib, run:\n"
                    f'python "{script}" "{work}" --slices\n',
                )
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "research.pc_transfer_emulator.photon_accounting.path_scan_plot",
                    str(work),
                    "--slices",
                ],
                check=True,
            )
            sys.stdout.write(f"{work / 'path_scan.pdf'}\n")
        else:
            _show_report(work, base)


if __name__ == "__main__":
    main()
