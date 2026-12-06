"""Launch or resume the Gadi escape-fraction validation and inspect its job records."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import NamedTemporaryFile

from research.pc_transfer_emulator.gadi_campaign.submit import JOB_ID, _live, _pbs, _recover, _save
from .protocol import FIT_COMMIT, MODEL_SHA256, SCENARIOS, SEEDS, redshifts


WORKER = "research/pc_transfer_emulator/fesc_validation/worker.pbs"
REPORT = "research.pc_transfer_emulator.fesc_validation.report"


def histories(work):
    for case in SCENARIOS:
        for seed in SEEDS:
            folder = Path(case) / f"seed{seed}"
            yield f"{case}.{seed}", case, seed, work / "evaluation" / folder / "complete.json"


def finish_if_ready(work):
    """Only one worker publishes the report, after every evaluation has a completion receipt."""
    if not all(path.is_file() for _, _, _, path in histories(work)):
        return
    with (work / "report.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if not (work / "reports" / "summary.json").is_file():
            subprocess.run([sys.executable, "-m", REPORT, "--evaluation", work / "evaluation",
                            "--output", work / "reports"], check=True)


def pin(repo, root, runs):
    path = root / "campaign.json"
    old = json.loads(path.read_text()) if path.exists() else {}
    revision = old.get("commit", "HEAD")
    commit = subprocess.check_output(["git", "-C", repo, "rev-parse", "--verify", f"{revision}^{{commit}}"],
                                     text=True).strip()
    parent = Path(os.environ.get("PC_LATE_PARENT", old.get("parent", runs /
                  "pc32_L256_64seeds_portable_v1"))).resolve()
    default_fit = runs / "pc_redshift_training_v1" / FIT_COMMIT / "fits" / "late" / "model.json"
    src = Path(os.environ.get("PC_FESC_MODEL", old.get("model_source", default_fit))).resolve()
    design = dict(commit=commit, parent=str(parent), model_source=str(src), model_sha256=MODEL_SHA256,
                  scenarios=SCENARIOS, seeds=list(SEEDS))
    if old and old != design:
        raise ValueError(f"Campaign settings differ from {path}. Use a separate PC_FESC_ROOT.")
    for filename in ("runtime.env", "python_path.txt", "compiler_path.txt", "native_source_path.txt"):
        if not (parent / filename).is_file():
            raise FileNotFoundError(parent / filename)
    work = root / commit
    (work / "logs").mkdir(parents=True, exist_ok=True)
    model = work / "model.json"
    data = (model if model.exists() else src).read_bytes()
    if hashlib.sha256(data).hexdigest() != MODEL_SHA256:
        raise ValueError("Incorrect frozen late opacity weights")
    if not model.exists():
        with NamedTemporaryFile(dir=work, delete=False) as tmp:
            tmp.write(data)
        os.replace(tmp.name, model)
    _save(path, design)
    return design, work


def current_job(attempt):
    if not attempt or attempt.get("ended"):
        return None
    if not attempt.get("job_id"):
        _recover(attempt)
    job = attempt.get("job_id")
    if job and _live(job):
        return job
    attempt["ended"] = True
    return None


def submit(repo, root, runs):
    root.mkdir(parents=True, exist_ok=True)
    with (root / "submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        config, work = pin(repo, root, runs)
        script = subprocess.check_output(["git", "-C", repo, "show", f"{config['commit']}:{WORKER}"], text=True)
        path = work / "jobs.json"
        manifest = json.loads(path.read_text()) if path.exists() else {"attempts": []}
        attempts = manifest["attempts"]
        pending = [(name, case, seed) for name, case, seed, receipt in histories(work) if not receipt.is_file()]
        if not pending and not (work / "reports" / "summary.json").is_file():
            pending = [("report", "", 0)]
        storage = len(SEEDS) * len(SCENARIOS) * len(redshifts()) * 128**3 * 16 / 2**30
        print(f"Campaign {work} (native arrays {storage:.1f} GiB plus temporary caches)", flush=True)
        if not pending:
            print(f"Complete: {work / 'reports' / 'summary.json'}")
        for name, case, seed in pending:
            prior = [a for a in attempts if a["task"] == name]
            live = current_job(prior[-1]) if prior else None
            if live:
                print(f"{name} active {live}")
                continue
            number = len(prior) + 1
            token = hashlib.sha256(f"{work}/{name}/{number}".encode()).hexdigest()[:12]
            log = work / "logs" / f"{name}.{number}.log"
            item = dict(task=name, attempt=number, name="fe" + token, log=str(log))
            attempts.append(item)
            _save(path, manifest)
            params = SCENARIOS[case] if case else {}
            env = dict(PC_F_WORK=str(work), PC_F_CASE=case or "report", PC_F_SEED=str(seed),
                       PC_F_PARENT=config["parent"], PC_F_LOGESC=str(params.get("log10_fesc10", 0)),
                       PC_F_SLOPE=str(params.get("alpha_esc", 0)))
            run = _pbs(["qsub", "-N", item["name"], "-o", str(log), "-v", ",".join(env)],
                       input=script, cwd=repo, env={**os.environ, **env})
            if run.returncode:
                raise RuntimeError(f"qsub failed for {name}: {run.stderr.strip()}")
            job = run.stdout.strip()
            if not JOB_ID.fullmatch(job):
                raise RuntimeError(f"Unexpected qsub response for {name}: {job!r}")
            item["job_id"] = job
            _save(path, manifest)
            print(f"{name} submitted {job} log={log}", flush=True)


def status(root):
    cfg = json.loads((root / "campaign.json").read_text())
    work = root / cfg["commit"]
    history = work / "jobs.json"
    latest = {a["task"]: a for a in json.loads(history.read_text())["attempts"]} if history.is_file() else {}
    rows = list(histories(work))
    print(f"Campaign {work}")
    for name, case, seed, receipt in rows:
        if receipt.is_file():
            print(f"{name} complete")
            continue
        attempt = latest.get(name)
        native = work / "native" / case / f"seed{seed}" / "native_timing.json"
        phase = "evaluation pending" if native.is_file() else "native generation pending"
        if attempt:
            job = current_job(attempt)
            phase += f", active {job}" if job else ", job exited before completion"
            phase += f", log={attempt['log']}"
        print(f"{name} {phase}")
    summary = work / "reports" / "summary.json"
    complete = sum(r[-1].is_file() for r in rows)
    print(f"{complete}/{len(rows)} histories complete. Report: {summary}" if summary.is_file()
          else f"{complete}/{len(rows)} histories complete. Final report pending.")
    if "report" in latest and not summary.is_file():
        print(f"Report job log: {latest['report']['log']}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=("submit", "status", "finish"), nargs="?", default="submit")
    cli.add_argument("--root", type=Path, help="Campaign root (default PC_FESC_ROOT)")
    cli.add_argument("--work", type=Path, help="Pinned worker directory for finish")
    args = cli.parse_args()
    if args.action == "finish":
        if args.work is None:
            cli.error("finish requires --work")
        finish_if_ready(args.work)
        return
    runs = Path("/g/data/qp00") / os.environ["USER"] / "21cmfast_runs"
    root = (args.root or Path(os.environ.get("PC_FESC_ROOT", runs / "pc_fesc_L256_v1"))).resolve()
    if args.action == "status":
        status(root)
    else:
        submit(Path(__file__).resolve().parents[3], root, runs)


if __name__ == "__main__":
    main()
