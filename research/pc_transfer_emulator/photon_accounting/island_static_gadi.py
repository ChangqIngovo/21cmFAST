"""Run static neutral-field studies in a single PBS allocation."""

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
COMPLETED_ORDERED_COMMIT = "74d301a1d353891aa4f06cd0ddf8bef67222ec16"
COMPLETED_REFINE_COMMIT = "69ada707bdcb13a74716fd0e0b5f91f73b6854b5"
CACHE_SCHEMA = "static-8L-96-to-384-v1"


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


def _cached_plan(plan: dict, cache: Path) -> dict:
    """Check a completed encoder using only metadata, then pin its directory."""
    cache = cache.resolve()
    prior = json.loads((cache / "campaign.json").read_text())
    if prior != {**plan, "commit": cache.name}:
        raise ValueError(f"Incompatible 8L input campaign at {cache}")
    summary = json.loads((cache / "summary.json").read_text())
    if (
        not isinstance(summary, dict)
        or summary.get("schema") != CACHE_SCHEMA
        or summary.get("complete") is not True
        or summary.get("all_training_encodings_converged") is not True
        or summary.get("periods") != 8
        or summary.get("encoder_directions") != 96
        or summary.get("reference_directions") != 384
        or summary.get("teacher_doses") != 32
        or summary.get("redshift") != 6.5
    ):
        raise ValueError(f"Incomplete or incompatible 8L summary at {cache}")
    for case in plan["cases"]:
        feature = cache / f"features_{case['seed']}_{case['arm']}.npz"
        if not feature.is_file() or not feature.stat().st_size:
            raise FileNotFoundError(f"Missing or empty feature file {feature}")
    return {**plan, "cache": str(cache)}


def _select_cache(plan: dict, root: Path, work: Path) -> dict:
    """Honor an explicit cache or resume the one pinned at first submission."""
    if specified := os.getenv("PC_STATIC_CACHE"):
        return _cached_plan(plan, Path(specified))
    manifest = work / "campaign.json"
    if manifest.is_file():
        pinned = json.loads(manifest.read_text())
        if "cache" in pinned:
            return _cached_plan(plan, Path(pinned["cache"]))
    summaries = sorted(
        root.glob("*/summary.json"),
        key=lambda p: (p.stat().st_mtime_ns, p.parent.name),
        reverse=True,
    )
    for summary in summaries:
        try:
            return _cached_plan(plan, summary.parent)
        except (FileNotFoundError, ValueError):
            continue
    raise FileNotFoundError(
        f"No compatible completed 8L cache under {root}. "
        "Set PC_STATIC_CACHE to the earlier campaign directory."
    )


def _check_readout(
    plan: dict, folder: Path, *, label: str, mode: str, metadata: dict
) -> None:
    """Verify paired summaries and fold receipts without reading the model arrays."""
    summary = json.loads((folder / "summary.json").read_text())
    expected = {
        "encoder": "ordered-prefix-extended-v2",
        "periods": 8,
        "redshift": 6.5,
        "encoder_directions": 384,
        "reference_directions": 384,
        "teacher_doses": 32,
        "min_fraction": 0.2,
        **metadata,
    }
    if (
        not isinstance(summary, dict)
        or summary.get("complete") is not True
        or any(summary.get(k) != v for k, v in expected.items())
    ):
        raise ValueError(f"Incompatible {label} summary at {folder}")
    for case in plan["cases"]:
        seed, arm = case["seed"], case["arm"]
        try:
            row = summary["folds"][str(seed)][mode]["fields"][arm]
        except (KeyError, TypeError) as exc:
            raise ValueError(f"Incomplete {label} summary at {folder}") from exc
        if not isinstance(row, dict) or "mae" not in row:
            raise ValueError(f"Invalid {label} summary at {folder}")
    for seed in {case["seed"] for case in plan["cases"]}:
        path = folder / f"model_except_{seed}.json"
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"Missing or empty {label} input {path}")


def _check_view(plan: dict, folder: Path, directions: int) -> None:
    """Check the cached source-only descriptor files without regenerating any."""
    for case in plan["cases"]:
        path = folder / f"ordered_{case['seed']}_{case['arm']}_{directions}.npz"
        if not path.is_file() or not path.stat().st_size:
            raise FileNotFoundError(f"Missing or empty ordered input {path}")


def _ordered_cache(plan: dict, cache: Path, work: Path) -> dict:
    """Verify the baseline revision and all 384-direction inputs without loading arrays."""
    cache = cache.resolve()
    if work.resolve().is_relative_to(cache):
        raise ValueError("Refinement requires a separate output directory")
    prior = json.loads((cache / "campaign.json").read_text())
    if prior != {**plan, "commit": COMPLETED_ORDERED_COMMIT, "encoder": "ordered"}:
        raise ValueError(f"Incompatible ordered campaign at {cache}")
    _check_readout(
        plan,
        cache,
        label="ordered",
        mode="guarded43",
        metadata={"schema": "ordered-8L-readouts-v1", "control_directions": 96},
    )
    _check_view(plan, cache, 384)
    return {**plan, "ordered_cache": str(cache)}


def _pinned_cache(name: str, revision: str, runs: Path, work: Path) -> Path:
    """Use explicit cache paths, then the recorded inputs, then the audited revision."""
    prefix = f"PC_STATIC_{name.upper()}"
    cache = os.getenv(f"{prefix}_CACHE")
    manifest = work / "campaign.json"
    if not cache and manifest.is_file():
        cache = json.loads(manifest.read_text()).get(f"{name}_cache")
    root = Path(os.getenv(f"{prefix}_ROOT", runs / f"pc_static_{name}_L256_8L_v1"))
    return Path(cache) if cache else root / revision


def _refine_plan(plan: dict, runs: Path, work: Path) -> dict:
    """Pin the original ordered campaign, using explicit overrides before defaults."""
    cache = _pinned_cache("ordered", COMPLETED_ORDERED_COMMIT, runs, work)
    return _ordered_cache(plan, cache, work)


def _topology_cache(plan: dict, refined: Path, work: Path) -> dict:
    """Check the frozen boundary readouts and the additional 96-direction view."""
    ordered = Path(plan["ordered_cache"])
    refined = refined.resolve()
    if work.resolve().is_relative_to(refined):
        raise ValueError("Topology requires a separate output directory")
    prior = json.loads((refined / "campaign.json").read_text())
    if prior != {**plan, "commit": COMPLETED_REFINE_COMMIT}:
        raise ValueError(f"Incompatible refinement campaign at {refined}")
    _check_readout(
        plan,
        refined,
        label="refinement",
        mode="boundary38",
        metadata={
            "schema": "ordered-refinement-v1",
            "cache": str(ordered),
            "cache_schema": "ordered-8L-readouts-v1",
        },
    )
    _check_view(plan, ordered, 96)
    return {**plan, "refine_cache": str(refined)}


def _worker(work: Path) -> None:
    if not os.getenv("PBS_JOBID") or os.getenv("PBS_NCPUS") != "32":
        raise RuntimeError("The experiment requires the 32-CPU PBS allocation")
    plan = json.loads((work / "campaign.json").read_text())
    long_path = plan.get("periods") == 8
    expected = _design(Path(plan["base"]), work.name, long_path=long_path)
    if long_path and "ordered_cache" in plan:
        expected = _ordered_cache(expected, Path(plan["ordered_cache"]), work)
        if "refine_cache" in plan:
            expected = _topology_cache(expected, Path(plan["refine_cache"]), work)
            if plan.get("priority") is True:
                expected["priority"] = True
    elif "cache" in plan:
        expected = _cached_plan(expected, Path(plan["cache"]))
    elif long_path and plan.get("encoder") == "ordered":
        expected["encoder"] = "ordered"
    if plan != expected:
        raise ValueError("Changed Gadi campaign")
    with (work / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        if not (work / "summary.json").exists():
            if "refine_cache" in plan:
                if plan.get("priority"):
                    from . import island_priority_study as study
                else:
                    from . import island_topology_study as study

                study.run(
                    work,
                    _inputs_8l(plan),
                    cache=Path(plan["ordered_cache"]),
                    refined=Path(plan["refine_cache"]),
                    threads=32,
                )
            elif "ordered_cache" in plan:
                from . import island_refine_study

                island_refine_study.run(
                    work,
                    _inputs_8l(plan),
                    cache=Path(plan["ordered_cache"]),
                    threads=32,
                )
            elif "cache" in plan:
                from . import island_cached_study

                island_cached_study.run(
                    work, _inputs_8l(plan), cache=Path(plan["cache"]), threads=32
                )
            elif plan.get("encoder") == "ordered":
                from . import island_ordered_study

                island_ordered_study.run(work, _inputs_8l(plan), threads=32)
            elif long_path:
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
        walltime = "08:00:00" if plan.get("priority") else "02:00:00"
        if (
            plan.get("periods") == 8
            and "cache" not in plan
            and "ordered_cache" not in plan
        ):
            walltime = "04:00:00" if plan.get("encoder") == "ordered" else "08:00:00"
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
                f"walltime={walltime}",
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
            "plan-cached",
            "submit-cached",
            "status-cached",
            "plan-ordered",
            "submit-ordered",
            "status-ordered",
            "plan-refine",
            "submit-refine",
            "status-refine",
            "plan-topology",
            "submit-topology",
            "status-topology",
            "plan-priority",
            "submit-priority",
            "status-priority",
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
    action, _, mode = args.action.partition("-")
    long_path = mode in ("8l", "cached", "ordered", "refine", "topology", "priority")
    if long_path:
        original = Path(os.getenv("PC_STATIC_8L_ROOT", runs / "pc_static_L256_8L_v1"))
        root = original
        if mode in ("cached", "ordered", "refine", "topology", "priority"):
            root = Path(
                os.getenv(
                    f"PC_STATIC_{mode.upper()}_ROOT",
                    runs / f"pc_static_{mode}_L256_8L_v1",
                )
            )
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
    if mode == "cached":
        plan = _select_cache(plan, original, work)
    elif mode in ("refine", "topology", "priority"):
        plan = _refine_plan(plan, runs, work)
        if mode in ("topology", "priority"):
            refined = _pinned_cache("refine", COMPLETED_REFINE_COMMIT, runs, work)
            plan = _topology_cache(plan, refined, work)
            if mode == "priority":
                plan["priority"] = True
    elif mode == "ordered":
        plan["encoder"] = "ordered"
    if action == "plan":
        sys.stdout.write(json.dumps(plan, indent=2) + "\n")
        return None
    _submit(work, plan)
    return _status(work, query=False)


if __name__ == "__main__":
    main()
