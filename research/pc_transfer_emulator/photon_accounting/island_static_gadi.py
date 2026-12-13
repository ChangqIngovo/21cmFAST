"""Replicate the 1L or 8L static model on the original Gadi inputs in one PBS allocation."""

import argparse
import fcntl
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

from research.pc_transfer_emulator.fesc_validation.submit import current_job
from research.pc_transfer_emulator.gadi_campaign.submit import JOB_ID, _pbs, _save

from . import angular_check, angular_checkpoint
from . import final_teacher_check as teacher
from .angular_checkpoint import _neutral
from .angular_gadi import COMPLETED_ANGULAR_COMMIT
from .path_scan_gadi import BASE_COMMIT
from .path_scan_report import _record, _slope_response

SCRIPT = "research/pc_transfer_emulator/photon_accounting/run_static_gadi.sh"
TRAIN = (107097, 107137)
TEST = 107031
IDENTITY = ("archive_sha256", "ic_sha256", "target_archive_sha256", "arrays")


def _teacher_receipt(path: Path, case: dict, periods: int, directions: int) -> dict:
    for name in ("core.npz", "checkpoint.npz", "result.json"):
        if not (path / name).is_file():
            raise FileNotFoundError(path / name)
    row = teacher._read(path / "result.json")
    ref = row["identity"]
    if (
        ref["settings"] != [periods, directions, 32]
        or ref["case"] != path.name
        or any(ref[key] != case[key] for key in IDENTITY)
    ):
        raise ValueError(f"Expected matching {periods}L teacher at {path}")
    return row


def _check_pair(case: dict, base: Path, scan: Path) -> dict:
    seed, z, arm = (case[k] for k in ("seed", "z", "arm"))
    p96 = angular_check.baseline_folder(scan, seed, z, arm)
    p384 = base / f"seed{seed}_z{z:g}_{arm}_{angular_check.VARIANT}"
    rows = {
        n: _teacher_receipt(path, case, 8, n) for n, path in ((96, p96), (384, p384))
    }
    if rows[96]["identity"]["kernel"] != rows[384]["identity"]["kernel"]:
        raise ValueError(f"Different angular kernels at {p384}")
    case.update(teacher96=str(p96), teacher384=str(p384))
    return rows


def _design(base: Path, commit: str, *, long_path: bool = False) -> dict:
    """Check small receipts on the login node. Defer array I/O to PBS."""
    prior = json.loads((base / "campaign.json").read_text())
    expected = COMPLETED_ANGULAR_COMMIT if long_path else BASE_COMMIT
    if prior["commit"] != expected or base.name != expected:
        raise ValueError(f"Expected original teacher campaign {expected}")
    if long_path:
        scan = Path(prior["scan"]).resolve()
        if (
            prior["scan_commit"] != angular_check.SCAN_COMMIT
            or scan.name != angular_check.SCAN_COMMIT
        ):
            raise ValueError("Expected the original 8L path scan")
        paired = {}
    matched, parent = (Path(prior[key]).resolve() for key in ("matched", "parent"))
    for name in (
        "runtime.env",
        "python_path.txt",
        "native_source_path.txt",
        "compiler_path.txt",
    ):
        if not (parent / name).is_file():
            raise FileNotFoundError(parent / name)
    cases = []
    for seed in (*TRAIN, TEST):
        z = 6.5 if long_path or seed == TEST else 7.5
        for arm in teacher.SLOPES:
            folder = matched / "native" / f"fid_{arm}" / f"seed{seed}" / f"z{z:g}"
            match = json.loads((folder / "match.json").read_text())
            receipt = json.loads((folder / "stock_receipt.json").read_text())
            anchor = teacher._anchor(seed, z, arm)
            if (
                (match["seed"], match["z"], match["scenario"])
                != (seed, z, f"fid_{arm}")
                or match["archive_sha256"] != anchor["native_sha256"]
                or receipt["array_sha256"]["s"] != anchor["source_sha256"]
            ):
                raise ValueError(f"Native archive differs from Gadi audit at {folder}")
            if not (folder / "native.npz").is_file():
                raise FileNotFoundError(folder / "native.npz")
            case = {
                "seed": seed,
                "z": z,
                "arm": arm,
                "native": str(folder),
                "archive_sha256": match["archive_sha256"],
                "target_archive_sha256": match["target_archive_sha256"],
                "ic_sha256": match["initial_density_sha256"],
                "arrays": receipt["array_sha256"],
            }
            if long_path:
                paired[arm] = _check_pair(case, base, scan)
            elif seed == TEST:
                path = base / f"seed{seed}_z{z:g}_{arm}_production"
                _teacher_receipt(path, case, 1, 96)
                case["teacher"] = str(path)
            if arm == "rising" and (
                case["arrays"]["c"] != cases[-1]["arrays"]["c"]
                or case["ic_sha256"] != cases[-1]["ic_sha256"]
                or case["target_archive_sha256"] != cases[-1]["target_archive_sha256"]
            ):
                raise ValueError(f"Unpaired slope inputs for seed {seed}")
            cases.append(case)
        if long_path:
            for order in (96, 384):
                _slope_response(
                    seed, z, 8, paired["falling"][order], paired["rising"][order]
                )
    plan = {"commit": commit, "parent": str(parent), "base": str(base), "cases": cases}
    if long_path:
        plan.update(periods=8, scan=str(scan), matched=str(matched))
    return plan


def _inputs(plan: dict) -> tuple:
    """Verify full archive digests, separate training and reconstruct both teacher fields."""
    import numpy as np

    training, heldout, records = {}, {}, []
    for case in plan["cases"]:
        folder = Path(case["native"])
        teacher.native.read_match(folder)
        fields = teacher._load(folder / "native.npz", {"array_sha256": case["arrays"]})
        s, c = fields["s"], fields["c"]
        seed, z, arm = (case[k] for k in ("seed", "z", "arm"))
        if seed in TRAIN:
            training[seed, arm] = s, c
            continue
        path = Path(case["teacher"])
        row = _record((seed, z, arm, 1), path)
        if any(row["identity"][key] != case[key] for key in IDENTITY):
            raise ValueError(f"Teacher and matched coeval differ at {path}")
        atoms = float(c.sum(dtype=np.longdouble))
        emitted = float(s.sum(dtype=np.longdouble))
        heldout[arm] = s, c, _neutral(path, row, c, atoms, emitted)
        records.append(row)
    _slope_response(TEST, 6.5, 1, *records)
    return training, heldout


def _inputs_8l(plan: dict) -> dict[tuple[int, str], tuple]:
    """Keep both angular labels in the same native cell order as the paired input."""
    base, scan, matched = (Path(plan[k]) for k in ("base", "scan", "matched"))
    cases = {}
    for case in plan["cases"]:
        seed, z, arm = (case[k] for k in ("seed", "z", "arm"))
        name = Path(case["teacher384"]).name
        y96, y384 = angular_checkpoint.load_pair(
            base, scan, matched, name, (seed, z, arm)
        )
        fields = teacher._load(
            Path(case["native"]) / "native.npz", {"array_sha256": case["arrays"]}
        )
        cases[seed, arm] = fields["s"], fields["c"], y96, y384
    if set(cases) != {(seed, arm) for seed, _, arm in angular_check.CASES.values()}:
        raise ValueError("Incomplete angular case set")
    return cases


def _worker(work: Path) -> None:
    if not os.getenv("PBS_JOBID") or os.getenv("PBS_NCPUS") != "32":
        raise RuntimeError("The experiment requires the 32-CPU PBS allocation")
    plan = json.loads((work / "campaign.json").read_text())
    long_path = plan.get("periods") == 8
    if plan != _design(Path(plan["base"]), work.name, long_path=long_path):
        raise ValueError("Changed Gadi campaign")
    with (work / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (work / "summary.json").exists():
            if long_path:
                from . import island_static_transfer

                island_static_transfer.run(work, _inputs_8l(plan), threads=32)
            else:
                from . import island_static_experiment

                training, heldout = _inputs(plan)
                island_static_experiment.run(work, training, heldout, threads=32)
        sys.stdout.write((work / "summary.json").read_text() + "\n")


def _submit(work: Path, plan: dict) -> None:
    work.mkdir(exist_ok=True, parents=True)
    with (work / "submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        manifest = work / "campaign.json"
        if manifest.exists() and json.loads(manifest.read_text()) != plan:
            raise ValueError(f"Input campaign changed at {manifest}")
        _save(manifest, plan)
        if (work / "summary.json").is_file():
            return
        path = work / "jobs.json"
        jobs = json.loads(path.read_text()) if path.exists() else []
        if jobs and current_job(jobs[-1]):
            _save(path, jobs)
            return
        script = subprocess.check_output(
            ["git", "show", f"{work.name}:{SCRIPT}"], text=True
        )
        project = os.getenv("PC_STATIC_PROJECT", "")
        if not re.fullmatch(r"[a-zA-Z0-9]+", project):
            raise ValueError("Set PC_STATIC_PROJECT to the PBS allocation project")
        token = hashlib.sha256(f"{work}/{len(jobs)}".encode()).hexdigest()[:11]
        job = {"name": "pcs" + token, "log": str(work / f"job-{len(jobs) + 1}.log")}
        jobs.append(job)
        _save(path, jobs)
        env = {"PC_STATIC_WORK": str(work), "PC_STATIC_PARENT": plan["parent"]}
        proc = _pbs(
            [
                "qsub",
                "-m",
                "n",
                "-P",
                project,
                "-l",
                f"storage=gdata/{project}+scratch/{project}",
                "-l",
                "walltime=08:00:00"
                if plan.get("periods") == 8
                else "walltime=02:00:00",
                "-N",
                job["name"],
                "-o",
                job["log"],
                "-v",
                ",".join(env),
            ],
            input=script,
            env={**os.environ, **env},
        )
        job_id = proc.stdout.strip()
        if proc.returncode or not JOB_ID.fullmatch(job_id):
            raise RuntimeError(
                f"Check PBS for {job['name']}: {proc.stdout} {proc.stderr}"
            )
        job["job_id"] = job_id
        _save(path, jobs)


def _status(work: Path, *, query: bool = True) -> None:
    info = {"directory": str(work)}
    if (work / "jobs.json").exists():
        last = json.loads((work / "jobs.json").read_text())[-1]
        info["last_attempt"] = last
        if query and not (work / "summary.json").exists():
            info["active"] = bool(current_job(last))
    if (work / "summary.json").is_file():
        info["summary"] = json.loads((work / "summary.json").read_text())
    sys.stdout.write(json.dumps(info, indent=2) + "\n")


def main():
    """Plan, submit or inspect the single-commit experiment."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "action",
        choices=(
            "plan",
            "submit",
            "status",
            "plan-8l",
            "submit-8l",
            "status-8l",
            "worker",
        ),
    )
    parser.add_argument("--work", type=Path)
    args = parser.parse_args()
    if args.action == "worker":
        return _worker(args.work)
    runs = Path(
        os.getenv("PC_STATIC_RUNS", Path.cwd().parent / "21cmfast_runs")
    ).resolve()
    long_path = args.action.endswith("-8l")
    action = args.action.removesuffix("-8l")
    if long_path:
        root = Path(os.getenv("PC_STATIC_8L_ROOT", runs / "pc_static_L256_8L_v1"))
        angular = Path(os.getenv("PC_ANGULAR_ROOT", runs / "pc_angular_checks_L256_v1"))
        base = angular / COMPLETED_ANGULAR_COMMIT
    else:
        root = Path(os.getenv("PC_STATIC_ROOT", runs / "pc_static_L256_v1"))
        base = Path(
            os.getenv(
                "PC_PATH_BASE", runs / "pc_final_teacher_checks_L256_v1" / BASE_COMMIT
            )
        )
    commit = subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip()
    work = root.resolve() / commit
    if action == "status":
        return _status(work)
    plan = _design(base.resolve(), commit, long_path=long_path)
    if action == "plan":
        sys.stdout.write(json.dumps(plan, indent=2) + "\n")
        return None
    _submit(work, plan)
    return _status(work, query=False)


if __name__ == "__main__":
    main()
