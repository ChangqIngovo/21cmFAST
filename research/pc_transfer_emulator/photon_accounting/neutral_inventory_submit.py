"""Inspect eligible production endpoints or submit one independent inventory recomputation."""

import argparse
import fcntl
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from research.pc_transfer_emulator.fesc_validation.submit import current_job
from research.pc_transfer_emulator.gadi_campaign.submit import JOB_ID, _pbs, _save

from . import island_v3_gadi_data as data
from . import neutral_inventory_gadi as engine

ENGINE = "research.pc_transfer_emulator.photon_accounting.neutral_inventory_gadi"
WORKER = "research/pc_transfer_emulator/photon_accounting/neutral_inventory_gadi.pbs"


def _workdirs(study, explicit, root):
    if explicit is not None:
        work = explicit.resolve()
        if not (work / "selection.json").is_file():
            raise ValueError(f"No signed production model selection at {work}")
        return [work]
    return sorted(
        p.parent.resolve()
        for p in root.glob("*/selection.json")
        if (p.parent / "campaign.json").is_file()
        and Path(
            json.loads((p.parent / "campaign.json").read_text())["study"]
        ).resolve()
        == study
    )


def _eligible(study, work):
    repo = Path(__file__).resolve().parents[3]
    revision = subprocess.check_output(
        ["git", "-C", repo, "rev-parse", "HEAD"], text=True
    ).strip()
    script = subprocess.check_output(
        [
            "git",
            "-C",
            repo,
            "show",
            f"{revision}:research/pc_transfer_emulator/photon_accounting/neutral_inventory_stage.sh",
        ]
    )
    record = data.read_result(work / "selection.json")
    if record["commit"] != work.name:
        raise ValueError("Production selection belongs to another archived commit")
    with tempfile.TemporaryDirectory(prefix="pc-inventory.") as temp:
        subprocess.run(
            ["bash", "-s", "--", repo, work.name, revision, temp],
            input=script,
            check=True,
        )
        env = {
            **os.environ,
            "PYTHONPATH": os.pathsep.join([temp, os.environ.get("PYTHONPATH", "")]),
        }
        raw = subprocess.check_output(
            [sys.executable, "-m", ENGINE, "list", "--study", study, "--work", work],
            text=True,
            cwd=temp,
            env=env,
        )
    cases = []
    for line in raw.splitlines():
        if line.strip():
            seed, z, arm = line.split()
            case = (int(seed), float(z), arm)
            if (
                not math.isfinite(case[1])
                or arm not in ("falling", "rising")
                or case in cases
            ):
                raise ValueError(
                    f"Invalid or duplicate audit case in listing: {line!r}"
                )
            cases.append(case)
    return cases


def _case_id(case):
    seed, z, arm = case
    return f"seed{seed}_z{z:g}_{arm}"


def _output_dir(study, work, root, revision, case):
    place = (root / work.name / revision / _case_id(case)).resolve()
    for parent in (study, work):
        if place == parent or parent in place.parents or place in parent.parents:
            raise ValueError(
                "Choose an inventory audit output outside the original study and its production archive"
            )
    return place


def _submit_one(repo, study, work, root, revision, case, *, retry=False):
    dest = _output_dir(study, work, root, revision, case)
    dest.mkdir(parents=True, exist_ok=True)
    result = dest / "result.json"
    with (dest / "pbs.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        path = dest / "pbs.json"
        spec = {
            "study": str(study),
            "work": str(work),
            "revision": revision,
            "case": list(case),
        }
        record = (
            json.loads(path.read_text())
            if path.exists()
            else {"inputs": spec, "attempts": []}
        )
        if record["inputs"] != spec:
            raise ValueError(
                f"Existing submission record belongs to another case at {dest}"
            )
        if result.exists():
            seed, z, arm = case
            selection_hash = engine.pilot._checksum(
                data.read_result(work / "selection.json")
            )
            source = next(
                (
                    score
                    for key, score in engine._candidates(work, selection_hash)
                    if key == case
                ),
                None,
            )
            if source is None:
                raise ValueError("Signed coeval is no longer eligible")
            row = source["arms"][arm]
            expected = {
                "seed": seed,
                "redshift": z,
                "slope": arm,
                "signed_raw_score_sha256": engine.pilot._checksum(source),
                "selection_sha256": selection_hash,
                "native_sha256": row["native_sha256"],
                "ic_sha256": row["ic_sha256"],
                "box_cMpc": 256.0,
                "periods": 8,
                "directions": 1536,
                "doses": 32,
            }
            if data.read_result(result)["identity"] != expected:
                raise ValueError(
                    f"Existing audit and source identities differ at {result}"
                )
            return f"Complete: {result}"
        attempts = record["attempts"]
        if attempts:
            live = current_job(attempts[-1])
            _save(path, record)
            if live:
                return f"Active {live}: {dest}"
            if not retry:
                raise RuntimeError(
                    f"Previous allocation stopped without a result. Inspect {attempts[-1]['log']} and run retry for this case."
                )
        elif retry:
            raise ValueError("No stopped attempt for this case. Use submit.")
        seed, z, arm = case
        token = hashlib.sha256(f"{dest}/{len(attempts)}".encode()).hexdigest()[:12]
        attempt = {
            "name": "ni" + token,
            "log": str(dest / f"pbs.{len(attempts) + 1}.log"),
        }
        script = subprocess.check_output(
            ["git", "-C", repo, "show", f"{revision}:{WORKER}"], text=True
        )
        runtime = Path(
            json.loads((study / "campaign.json").read_text())["parent"]
        ).resolve()
        env = {
            "PC_INV_REVISION": revision,
            "PC_INV_STUDY": str(study),
            "PC_INV_WORK": str(work),
            "PC_INV_OUTPUT": str(dest),
            "PC_INV_RUNTIME": str(runtime),
            "PC_INV_SEED": str(seed),
            "PC_INV_Z": f"{z:g}",
            "PC_INV_ARM": arm,
        }
        attempts.append(attempt)
        _save(path, record)
        job = _pbs(
            ["qsub", "-N", attempt["name"], "-o", attempt["log"], "-v", ",".join(env)],
            env={**os.environ, **env},
            cwd=repo,
            input=script,
        )
        job_id = job.stdout.strip()
        if job.returncode or not JOB_ID.fullmatch(job_id):
            raise RuntimeError(f"qsub failed: {job.stderr} {job.stdout}")
        attempt["job_id"] = job_id
        _save(path, record)
        return f"Submitted {job_id}. Results: {result}"


def main():
    """List candidates and explicitly bound submission to one selected field."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("list", "submit", "retry"))
    cli.add_argument(
        "case", nargs="*", metavar="CASE", help="seed redshift rising|falling"
    )
    cli.add_argument("--study", required=True, type=Path)
    cli.add_argument("--work", type=Path)
    cli.add_argument("--work-root", required=True, type=Path)
    cli.add_argument("--audit-root", required=True, type=Path)
    args = cli.parse_args()
    study = args.study.resolve()
    works = _workdirs(study, args.work, args.work_root)
    if not works:
        if args.action == "list":
            sys.stdout.write(
                f"No completed model selection under {args.work_root}. Set PC_INVENTORY_WORK to select a different production archive.\n"
            )
            return
        cli.error(
            "A completed production selection is required. Run list to see available source runs."
        )
    if args.action == "list":
        if args.case:
            cli.error("list takes no case arguments")
        for work in works:
            eligible = _eligible(study, work)
            sys.stdout.write(f"Source {work}\nEligible fields {len(eligible)}\n")
            for seed, z, arm in eligible:
                sys.stdout.write(f"{seed} {z:g} {arm}\n")
        return
    if len(works) != 1:
        cli.error(
            "Multiple production archives found. Set PC_INVENTORY_WORK to one of the directories shown by list."
        )
    work = works[0]
    eligible = _eligible(study, work)
    if not args.case and len(eligible) == 1:
        case = eligible[0]
    elif args.case:
        if len(args.case) != 3:
            cli.error("Supply seed, redshift and rising|falling")
        try:
            case = (int(args.case[0]), float(args.case[1]), args.case[2])
        except ValueError:
            cli.error("Expected a numeric seed and redshift")
    elif not eligible:
        sys.stdout.write(f"No eligible fields at {work}.\n")
        return
    else:
        cli.error(
            "Multiple eligible fields. Specify one seed, redshift and slope from list."
        )
    if case not in eligible:
        cli.error(f"{case} is outside the signed eligible fields at {work}")
    repo = Path(__file__).resolve().parents[3]
    revision = subprocess.check_output(
        ["git", "-C", repo, "rev-parse", "HEAD"], text=True
    ).strip()
    message = _submit_one(
        repo,
        study,
        work,
        args.audit_root.resolve(),
        revision,
        case,
        retry=args.action == "retry",
    )
    sys.stdout.write(message + "\n")


if __name__ == "__main__":
    main()
