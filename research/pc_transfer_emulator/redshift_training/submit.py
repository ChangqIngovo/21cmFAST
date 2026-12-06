"""Submit the matched-redshift training experiment and resume its pinned PBS jobs."""
import argparse
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess

from research.pc_transfer_emulator.gadi_campaign.protocol import redshifts, seeds
from research.pc_transfer_emulator.gadi_campaign.submit import JOB_ID, _live, _pbs, _recover, _save


WORKER = "research/pc_transfer_emulator/redshift_training/worker.pbs"
TRAIN_SEED = 34791
SHARDS = 4


def stages():
    yield "native", ()
    shards = tuple(f"collect{i}" for i in range(SHARDS))
    for shard in shards:
        yield shard, ("native",)
    yield "fit", shards
    evaluation = tuple(f"eval{seed}" for seed in seeds())
    for task in evaluation:
        yield task, ("fit",)
    yield "report", evaluation


def marker(work, task):
    if task == "fit":
        return work / "fits" / "training.json"
    if task.startswith("eval"):
        return work / "evaluation" / f"seed{task[4:]}" / "complete.json"
    if task == "report":
        return work / "reports" / "summary.json"
    return work / "done" / task


def design(repo, root, runs):
    path = root / "campaign.json"
    original = json.loads(path.read_text()) if path.exists() else {}
    revision = original.get("commit", "HEAD")
    commit = subprocess.check_output(
        ["git", "-C", repo, "rev-parse", "--verify", f"{revision}^{{commit}}"], text=True
    ).strip()
    prior = Path(os.environ.get("PC_VALIDATION_ROOT", original.get(
        "validation_root", runs / "pc_relu_L256_64seeds_v1"))).resolve()
    parent = Path(os.environ.get("PC_LATE_PARENT", original.get(
        "parent", runs / "pc32_L256_64seeds_portable_v1"))).resolve()
    # The archived N128 replay is reusable even if that seed was generated in
    # another campaign. Never merge an unrelated training run into this one.
    default_training = prior / "native" / f"seed{TRAIN_SEED}"
    if not default_training.is_dir():
        default_training = root / commit / "native" / f"seed{TRAIN_SEED}"
    native = Path(os.environ.get("PC_TRAIN_NATIVE", original.get("training_native", default_training))).resolve()
    params = dict(schema=1, commit=commit, validation_root=str(prior), parent=str(parent),
                  training_native=str(native), training_seed=TRAIN_SEED, shards=SHARDS,
                  redshifts=list(redshifts()), evaluation_seeds=list(seeds()))
    if original and params != original:
        raise ValueError(f"Settings differ from the pinned experiment in {path}. Choose a new PC_REDSHIFT_ROOT.")
    return params


def check_inputs(config):
    parent = Path(config["parent"])
    missing = [str(parent / name) for name in ("runtime.env", "python_path.txt",
               "compiler_path.txt", "native_source_path.txt") if not (parent / name).is_file()]
    for seed in config["evaluation_seeds"]:
        directory = Path(config["validation_root"]) / "native" / f"seed{seed}"
        for name in ["native_run.json", *(f"z{z:g}.{suffix}" for z in config["redshifts"]
                                         for suffix in ("npz", "json"))]:
            if not (directory / name).is_file():
                missing.append(str(directory / name))
    if missing:
        raise FileNotFoundError(f"{len(missing)} required production input files missing. First: {missing[:4]}")


def run(repo, root, runs):
    root.mkdir(exist_ok=True, parents=True)
    with (root / "submit.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        config = design(repo, root, runs)
        commit = config["commit"]
        work = root / commit
        check_inputs(config)
        script = subprocess.check_output(["git", "-C", repo, "show", f"{commit}:{WORKER}"], text=True)
        for folder in (work / "logs", work / "done"):
            folder.mkdir(parents=True, exist_ok=True)
        _save(root / "campaign.json", config)
        record = work / "submission.json"
        history = json.loads(record.read_text()) if record.exists() else {"attempts": []}
        active = {}
        for attempt in history["attempts"]:
            if attempt.get("ended"):
                continue
            if not attempt.get("job_id"):
                _recover(attempt)
            job = attempt.get("job_id")
            if job and _live(job):
                active[attempt["task"]] = job
            else:
                attempt["ended"] = True
        _save(record, history)
        print(f"Output {work}", flush=True)
        for task, parents in stages():
            if marker(work, task).is_file():
                continue
            if task in active:
                print(f"{task} active {active[task]}")
                continue
            pending = {key: active[key] for key in parents if not marker(work, key).is_file()}
            index = 1 + sum(a["task"] == task for a in history["attempts"])
            token = hashlib.sha256(f"{work}\n{task}\n{index}".encode()).hexdigest()[:12]
            attempt = dict(task=task, name="zr" + token, attempt=index)
            history["attempts"].append(attempt)
            _save(record, history)
            env = {"PC_Z_WORK": str(work), "PC_Z_TASK": task, "PC_Z_PARENT": config["parent"],
                   "PC_Z_NATIVE": config["training_native"], "PC_Z_PRIOR": config["validation_root"],
                   "PC_Z_TRAIN_SEED": str(config["training_seed"]), "PC_Z_SHARDS": str(config["shards"])}
            log = work / "logs" / f"{task}.{index}.log"
            args = ["qsub", "-N", attempt["name"], "-o", str(log), "-v", ",".join(env)]
            while True:
                # afterany allows a retry to release downstream jobs even after a
                # failed prerequisite. The worker checks success before doing work.
                dep = ["-W", "depend=afterany:" + ":".join(pending.values())] if pending else []
                proc = _pbs(args + dep, cwd=repo, input=script, env={**os.environ, **env})
                if proc.returncode == 0:
                    job = proc.stdout.strip()
                    break
                _recover(attempt)
                if attempt.get("job_id"):
                    job = attempt["job_id"]
                    break
                remaining = {key: j for key, j in pending.items() if not marker(work, key).is_file()}
                if len(remaining) == len(pending):
                    raise RuntimeError(f"qsub failed for {task}: {proc.stderr.strip()}")
                attempt.pop("ended", None)
                pending = remaining
            if not JOB_ID.fullmatch(job):
                raise RuntimeError(f"Unexpected qsub response for {task}: {job!r}")
            active[task] = attempt["job_id"] = job
            _save(record, history)
            print(f"{task} submitted {job} log={log}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, help="Experiment directory, defaults to PC_REDSHIFT_ROOT")
    args = parser.parse_args()
    runs = Path("/g/data/qp00") / os.environ["USER"] / "21cmfast_runs"
    root = args.root or Path(os.environ.get("PC_REDSHIFT_ROOT", runs / "pc_redshift_training_v1"))
    run(Path(__file__).resolve().parents[3], root.resolve(), runs)


if __name__ == "__main__":
    main()
