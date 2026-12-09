"""Submit six 384-direction coevals and validate them against archived 8L fields."""

import argparse
import fcntl
import json
import os
import subprocess
import sys
from pathlib import Path

from .angular_check import CASES, SCAN_COMMIT, check_baseline, run_case, write_report
from .path_scan_gadi import _dispatch_cases

COMPLETED_ANGULAR_COMMIT = "c11b5bfc4d17b0123763996bdc88bfeb7cf508af"


def _report(work: Path, scan: Path) -> None:
    with (work / "report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        result = write_report(work, scan)
    keys = ("completed", "expected", "complete", "all_checks_passed")
    shown = {"work_directory": str(work), **{k: result[k] for k in keys if k in result}}
    sys.stdout.write(json.dumps(shown, indent=2) + "\n")


def _submit(repo: Path, work: Path, scan: Path) -> None:
    previous = json.loads((scan / "campaign.json").read_text())
    prior_summary = json.loads((scan / "summary.json").read_text())
    if (
        previous["commit"] != SCAN_COMMIT
        or not prior_summary["complete"]
        or prior_summary["completed"] != 72
    ):
        raise ValueError(f"Expected the completed 72-field path scan at {scan}")
    matched = Path(previous["matched"]).resolve()
    parent = Path(previous["parent"]).resolve()
    for filename in (
        "runtime.env",
        "python_path.txt",
        "compiler_path.txt",
        "native_source_path.txt",
    ):
        if not (parent / filename).is_file():
            raise FileNotFoundError(parent / filename)
    for seed, z, slope in CASES.values():
        check_baseline(scan, seed, z, slope)
        native = matched / "native" / f"fid_{slope}" / f"seed{seed}" / f"z{z:g}"
        for filename in ("match.json", "stock_receipt.json", "native.npz"):
            if not (native / filename).is_file():
                raise FileNotFoundError(native / filename)
    design = {
        "commit": work.name,
        "scan": str(scan),
        "scan_commit": SCAN_COMMIT,
        "matched": str(matched),
        "parent": str(parent),
    }
    _dispatch_cases(repo, work, design, CASES, "angular_gadi")
    _report(work, scan)


def main() -> None:
    """Launch, resume, or report the angular validation in the archived Python runtime."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "action", choices=("submit", "status", "worker", "morphology", "xhi")
    )
    cli.add_argument("--work", type=Path)
    cli.add_argument("--case", choices=CASES)
    cli.add_argument("--threads", type=int)
    args = cli.parse_args()
    if args.action == "worker":
        if not (args.work and args.case and args.threads and args.threads > 0):
            cli.error("worker requires --work, --case and positive --threads")
        work = args.work.resolve()
        design = json.loads((work / "campaign.json").read_text())
        if design["commit"] != work.name or design["scan_commit"] != SCAN_COMMIT:
            raise ValueError("Worker or baseline differs from the submitted revision")
        run_case(work, Path(design["matched"]), args.case, args.threads)
        if all((work / case / "result.json").is_file() for case in CASES):
            _report(work, Path(design["scan"]))
        return
    repo = Path(__file__).resolve().parents[3]
    runs = Path("/g/data/qp00") / os.environ["USER"] / "21cmfast_runs"
    root = Path(os.getenv("PC_ANGULAR_ROOT", runs / "pc_angular_checks_L256_v1"))
    if args.action in ("morphology", "xhi"):
        work = (args.work or root / COMPLETED_ANGULAR_COMMIT).resolve()
        if args.action == "xhi":
            from .angular_xhi_report import report_xhi

            report_xhi(work)
        else:
            from .angular_morphology import report_morphology

            report_morphology(work)
        return
    commit = subprocess.check_output(
        ["git", "-C", repo, "rev-parse", "HEAD"], text=True
    ).strip()
    work = (args.work or root / commit).resolve()
    if args.action == "status":
        manifest = work / "campaign.json"
        if not manifest.is_file():
            cli.exit(1, f"No submitted angular check at {work}\n")
        _report(work, Path(json.loads(manifest.read_text())["scan"]))
    else:
        if args.work is not None:
            cli.error("--work selects an existing run for status")
        scan = Path(
            os.getenv("PC_ANGULAR_SCAN", runs / "pc_path_scan_L256_v1" / SCAN_COMMIT)
        )
        _submit(repo, work, scan.resolve())


if __name__ == "__main__":
    main()
