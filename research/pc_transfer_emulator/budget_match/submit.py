"""Submit, resume, or inspect the Gadi matched-budget comparison."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from research.pc_transfer_emulator.fesc_validation.protocol import SEEDS, redshifts
from research.pc_transfer_emulator.fesc_validation.submit import current_job
from research.pc_transfer_emulator.gadi_campaign.submit import JOB_ID, _pbs, _save


PRIOR_COMMIT = "3c8d57095a5d5da6951b57d057fecd70e36e018b"
WORKER = "research/pc_transfer_emulator/budget_match/worker.pbs"
SHARDS = 4


def partitions():
    for seed in SEEDS:
        for shard in range(SHARDS):
            yield f"seed{seed}.{shard}", seed, shard


def receipt(work, task):
    return work / "shards" / f"{task}.json"


def report_ready(work):
    return (work / "reports" / "summary.json").is_file()


def finish(work, seed=None, shard=None):
    if seed is not None or shard is not None:
        if seed not in SEEDS or shard not in range(SHARDS):
            raise ValueError("Unknown seed/shard")
        _save(receipt(work, f"seed{seed}.{shard}"),
              dict(commit=work.name, seed=seed, shard=shard, redshifts=redshifts()[shard::SHARDS]))
    if not all(receipt(work, key).is_file() for key, _, _ in partitions()):
        return
    with (work / "report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not report_ready(work):
            subprocess.run([sys.executable, "-m", "research.pc_transfer_emulator.budget_match.report",
                            "--root", str(work)], check=True)


def runtime_paths(root, runs):
    manifest = root / "campaign.json"
    old = json.loads(manifest.read_text()) if manifest.is_file() else {}
    prior = Path(os.getenv("PC_BUDGET_PRIOR", old.get("prior", runs / "pc_fesc_L256_v1" / PRIOR_COMMIT))).resolve()
    if root == prior or root in prior.parents or prior in root.parents:
        raise ValueError("Use separate PC_BUDGET_ROOT and prior campaign directories.")
    prior_cfg = prior.parent / "campaign.json"
    parent_default = runs / "pc32_L256_64seeds_portable_v1"
    if prior_cfg.is_file():
        parent_default = json.loads(prior_cfg.read_text()).get("parent", parent_default)
    parent = Path(os.getenv("PC_LATE_PARENT", old.get("parent", parent_default))).resolve()
    return old, prior, parent


def submit(repo, root, runs):
    root = root.resolve()
    runtime_paths(root, runs)
    root.mkdir(parents=True, exist_ok=True)
    with (root / "submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        old, prior, parent = runtime_paths(root, runs)
        revision = old.get("commit", "HEAD")
        commit = subprocess.check_output(["git", "-C", repo, "rev-parse", "--verify", f"{revision}^{{commit}}"],
                                         text=True).strip()
        config = dict(commit=commit, prior=str(prior), parent=str(parent), seeds=list(SEEDS), shards=SHARDS)
        if old and old != config:
            raise ValueError(f"Settings differ from {root / 'campaign.json'}. Use a separate PC_BUDGET_ROOT.")
        for name in ("runtime.env", "python_path.txt", "compiler_path.txt", "native_source_path.txt"):
            if not (parent / name).is_file():
                raise FileNotFoundError(parent / name)
        for case in ("fid_falling", "fid_flat", "fid_rising"):
            for seed in SEEDS:
                native = prior / "native" / case / f"seed{seed}" / "native_run.json"
                if not native.is_file():
                    raise FileNotFoundError(native)
        script = subprocess.check_output(["git", "-C", repo, "show", f"{commit}:{WORKER}"], text=True)
        work = root / commit
        for folder in ("logs", "shards"):
            (work / folder).mkdir(parents=True, exist_ok=True)
        _save(root / "campaign.json", config)
        path = work / "jobs.json"
        manifest = json.loads(path.read_text()) if path.is_file() else {"attempts": []}
        print(f"Campaign {work}", flush=True)
        pending = [task for task in partitions() if not receipt(work, task[0]).is_file()]
        if not pending:
            if report_ready(work):
                print(work / "reports" / "summary.json")
                return
            pending = [("report", 0, 0)]
        for key, seed, shard in pending:
            history = [a for a in manifest["attempts"] if a["task"] == key]
            live = current_job(history[-1]) if history else None
            if live:
                print(f"{key} active {live}", flush=True)
                continue
            attempt = len(history) + 1
            token = hashlib.sha256(f"{work}/{key}/{attempt}".encode()).hexdigest()[:12]
            log = work / "logs" / f"{key}.{attempt}.log"
            record = dict(task=key, attempt=attempt, name=f"bm{token}", log=str(log))
            manifest["attempts"].append(record)
            _save(path, manifest)
            env = dict(PC_BM_WORK=str(work), PC_BM_PRIOR=str(prior), PC_BM_PARENT=str(parent),
                       PC_BM_TASK=key, PC_BM_SEED=str(seed), PC_BM_SHARD=str(shard), PC_BM_SHARDS=str(SHARDS))
            p = _pbs(["qsub", "-N", record["name"], "-o", str(log), "-v", ",".join(env)], input=script,
                     cwd=repo, env={**os.environ, **env})
            if p.returncode or not JOB_ID.fullmatch(p.stdout.strip()):
                raise RuntimeError(f"qsub failed for {key}: {p.stderr.strip()} {p.stdout.strip()}")
            record["job_id"] = p.stdout.strip()
            _save(path, manifest)
            print(f"{key} submitted {record['job_id']} log={log}", flush=True)


def status(root):
    cfg_path = root / "campaign.json"
    if not cfg_path.is_file():
        print(f"No campaign manifest at {cfg_path}")
        return
    cfg = json.loads(cfg_path.read_text())
    work = root / cfg["commit"]
    jobs = work / "jobs.json"
    latest = {a["task"]: a for a in json.loads(jobs.read_text())["attempts"]} if jobs.is_file() else {}
    complete = 0
    print(f"Campaign {work}")
    for key, _, _ in partitions():
        if receipt(work, key).is_file():
            complete += 1
            print(f"{key} complete")
        elif key in latest:
            job = current_job(latest[key])
            state = f"active {job}" if job else "exited before completion"
            print(f"{key} {state} log={latest[key]['log']}")
        else:
            print(f"{key} pending submission")
    print(f"{complete}/{len(SEEDS) * SHARDS} shards complete.")
    print(work / "reports" / "summary.json" if report_ready(work) else "Report pending.")
    if "report" in latest and not report_ready(work):
        print(f"Report log {latest['report']['log']}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("submit", "status", "finish"), nargs="?", default="submit")
    parser.add_argument("--root", type=Path)
    parser.add_argument("--work", type=Path)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--shard", type=int)
    args = parser.parse_args()
    if args.action == "finish":
        if args.work is None:
            parser.error("finish requires --work")
        finish(args.work, args.seed, args.shard)
        return
    runs = Path("/g/data/qp00") / os.environ["USER"] / "21cmfast_runs"
    root = (args.root or Path(os.getenv("PC_BUDGET_ROOT", runs / "pc_budget_match_L256_v1"))).resolve()
    if args.action == "submit":
        submit(Path(__file__).resolve().parents[3], root, runs)
    else:
        status(root)


if __name__ == "__main__":
    main()
