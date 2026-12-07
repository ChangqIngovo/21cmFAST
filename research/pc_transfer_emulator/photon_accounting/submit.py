"""Submit and resume the L256 photon-accounting comparison on Gadi."""
import argparse
import fcntl
import getpass
import hashlib
import json
import os
from pathlib import Path
import subprocess

from research.pc_transfer_emulator.budget_match.submit import partitions, receipt, report_ready, status as shard_status
from research.pc_transfer_emulator.fesc_validation.submit import current_job
from research.pc_transfer_emulator.fesc_validation.protocol import MODEL_SHA256, SEEDS, redshifts
from research.pc_transfer_emulator.gadi_campaign.submit import JOB_ID, _pbs, _save

MATCHED_COMMIT = "b70792acd5ead0abdaa6f5755f3a38a511cac677"
WORKER = "research/pc_transfer_emulator/photon_accounting/worker.pbs"


def finish(work, seed=None, shard=None):
    if seed is not None:
        tasks = {name: (s, i) for name, s, i in partitions()}
        key = f"seed{seed}.{shard}"
        if key not in tasks:
            raise ValueError("Invalid completed partition")
        if seed == SEEDS[0] and shard == 0 and not (work / "thresholds" / f"seed{seed}" / "threshold_scan.json").is_file():
            raise FileNotFoundError("Missing threshold scan")
        if seed == SEEDS[0] and shard == 0:
            from .campaign import endpoint_summary
            endpoint_summary(work)
        if shard == 0 and not (work / "continuity" / f"seed{seed}.json").is_file():
            raise FileNotFoundError(f"Missing paired native threshold perturbations for seed {seed}")
        _save(receipt(work, key), dict(commit=work.name, seed=seed, shard=shard, redshifts=redshifts()[shard::4]))
    if all(receipt(work, key).is_file() for key, _, _ in partitions()):
        with (work / "report.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if not report_ready(work):
                from .campaign import report
                print(json.dumps(report(work), indent=2), flush=True)


def config(repo, root, runs):
    p = root / "campaign.json"
    old = json.loads(p.read_text()) if p.is_file() else {}
    revision = old.get("commit", "HEAD")
    commit = subprocess.check_output(["git", "-C", repo, "rev-parse", "--verify", f"{revision}^{{commit}}"], text=True).strip()
    matched = Path(os.getenv("PC_ACCOUNTING_MATCHED", old.get("matched", runs / "pc_budget_match_L256_v1" / MATCHED_COMMIT))).resolve()
    previous = json.loads((matched.parent / "campaign.json").read_text())
    completed = json.loads((matched / "reports" / "summary.json").read_text())
    if (not completed["complete"] or completed["commit"] != MATCHED_COMMIT or previous["commit"] != MATCHED_COMMIT
            or completed["seeds"] != list(SEEDS) or completed["redshifts"] != list(redshifts())
            or completed["paired_epochs"] != len(SEEDS)*len(redshifts())):
        raise ValueError("Prior 3-seed, 48-redshift campaign is incomplete or has a different design")
    parent = Path(os.getenv("PC_LATE_PARENT", old.get("parent", previous["parent"]))).resolve()
    prior = Path(os.getenv("PC_ACCOUNTING_ORIGINAL", old.get("prior", previous["prior"]))).resolve()
    work = root / commit
    for source in (matched, prior, parent):
        if source == root or root in source.parents or source in root.parents:
            raise ValueError(f"Output and input locations must be separate: {root}, {source}")
    for n in ("runtime.env", "python_path.txt", "compiler_path.txt", "native_source_path.txt"):
        if not (parent/n).is_file():
            raise FileNotFoundError(parent/n)
    for seed in SEEDS:
        if not (prior / "native" / "fid_flat" / f"seed{seed}" / "native_run.json").is_file():
            raise FileNotFoundError(f"Original native data for seed {seed}: {prior}")
    model = prior / "model.json"
    if hashlib.sha256(model.read_bytes()).hexdigest() != MODEL_SHA256:
        raise ValueError(f"Frozen finite opacity model fingerprint failed at {model}")
    val = dict(commit=commit, matched=str(matched), prior=str(prior), parent=str(parent))
    if old and old != val:
        raise ValueError(f"Design differs from {p}; use a fresh output root")
    return val, work


def submit(repo, root, runs):
    root.mkdir(exist_ok=True, parents=True)
    with (root / "submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        cfg, work = config(repo, root, runs)
        for name in ("logs", "shards"):
            (work/name).mkdir(exist_ok=True, parents=True)
        script = subprocess.check_output(["git", "-C", repo, "show", f"{cfg['commit']}:{WORKER}"], text=True)
        _save(root / "campaign.json", cfg)
        path = work / "jobs.json"
        jobs = json.loads(path.read_text()) if path.exists() else {"attempts":[]}
        pending = [t for t in partitions() if not receipt(work, t[0]).is_file()]
        if not pending and not report_ready(work):
            pending = [("report", 0, 0)]
        print(work, flush=True)
        for key, seed, shard in pending:
            history = [s for s in jobs["attempts"] if s["task"] == key]
            if history and current_job(history[-1]):
                print(key, "already active", flush=True)
                continue
            attempt = len(history)+1
            token = hashlib.sha256(f"{work}/{key}/{attempt}".encode()).hexdigest()[:12]
            log = work / "logs" / f"{key}.{attempt}.log"
            record = dict(task=key, attempt=attempt, log=str(log), name=f"pa{token}")
            jobs["attempts"].append(record)
            _save(path, jobs)
            env = dict(PA_WORK=str(work), PA_PARENT=cfg["parent"], PA_MATCHED=cfg["matched"], PA_PRIOR=cfg["prior"],
                       PA_TASK=key, PA_SHARD=str(shard), PA_SEED=str(seed))
            got = _pbs(["qsub", "-N", record["name"], "-o", str(log), "-v", ",".join(env)], input=script,
                       cwd=repo, env={**os.environ, **env})
            job = got.stdout.strip()
            if got.returncode or not JOB_ID.fullmatch(job):
                raise RuntimeError(f"qsub failed for {key}: {job} {got.stderr.strip()}")
            record["job_id"] = job
            _save(path, jobs)
            print(key, job, log, flush=True)
        print("Report:", work/"reports"/"summary.json", flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("action", choices=("submit", "status", "finish"), nargs="?", default="submit")
    p.add_argument("--root", type=Path)
    p.add_argument("--work", type=Path)
    p.add_argument("--seed", type=int)
    p.add_argument("--shard", type=int)
    a = p.parse_args()
    if a.action == "finish":
        if not a.work:
            p.error("finish needs a --work directory")
        finish(a.work, a.seed, a.shard)
        return
    runs = Path("/g/data/qp00") / (os.getenv("USER") or getpass.getuser()) / "21cmfast_runs"
    root = (a.root or Path(os.getenv("PC_ACCOUNTING_ROOT", runs/"pc_photon_accounting_L256_v2"))).resolve()
    if a.action == "submit":
        submit(Path(__file__).resolve().parents[3], root, runs)
    else:
        shard_status(root)
        manifest = root/"campaign.json"
        if manifest.is_file():
            work = root/json.loads(manifest.read_text())["commit"]
            scan = work/"thresholds"/f"seed{SEEDS[0]}"/"threshold_scan.json"
            replay = work/"endpoint_replay"/"seed105242_z6.json"
            if scan.is_file():
                print(f"Threshold scan: {scan}")
            if replay.is_file():
                result = json.loads(replay.read_text())
                print(f"Historical endpoint ({result['status']}): {replay}")
            summary = work / "reports" / "summary.json"
            if summary.is_file():
                result = json.loads(summary.read_text())
                print("Last published scientific checks")
                for gate in ("continuous_ES_validation", "production_finite_validation"):
                    passed = result.get(gate, {}).get("passed")
                    state = {True: "passed", False: "failed", None: "unavailable"}[passed]
                    print(f"{gate}: {state}")
            print(f"Campaign summary path: {summary}")


if __name__ == "__main__":
    main()
