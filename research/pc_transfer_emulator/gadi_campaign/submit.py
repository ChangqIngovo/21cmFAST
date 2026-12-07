"""Submit independent seed histories to PBS in bounded chains, preserving completed work."""
import fcntl
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import tempfile

from .protocol import CONTROL_SEEDS, METHOD, seeds
from .report import seed_finished


PBS_SCRIPT = "research/pc_transfer_emulator/causal_opaque/validate_gadi.pbs"
JOB_ID = re.compile(r"[1-9]\d*(?:\.[a-zA-Z0-9_.-]+)?(?:@[a-zA-Z0-9_.-]+)?")


def _pbs(argv, **kwargs):
    return subprocess.run(argv, text=True, capture_output=True, timeout=60, **kwargs)


def _live(job):
    p = _pbs(["qstat", "-f", job])
    if p.returncode:
        if re.search(r"\b(?:Unknown Job Id(?:entifier)?|Job has finished)\b", p.stderr, re.I):
            return False
        raise RuntimeError(f"Cannot determine state of {job}: {p.stderr.strip()}")
    state = re.search(r"^\s*job_state\s*=\s*([A-Z])\s*$", p.stdout, re.M)
    if not state:
        raise RuntimeError(f"Missing PBS job_state for {job}")
    return state[1] not in {"F", "C", "X"}


def _save(path, manifest):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            json.dump(manifest, stream, indent=2)
            stream.write("\n")
            stream.flush()
            os.fsync(stream.fileno())
        except BaseException:
            tmp.unlink(missing_ok=True)
            raise
    os.replace(tmp, path)


def _recover(record):
    """Look up a submission interrupted between qsub and saving its returned job ID."""
    p = _pbs(["qselect", "-N", record["name"]])
    if p.returncode:
        raise RuntimeError(f"Cannot reconcile PBS job {record['name']}: {p.stderr.strip()}")
    ids = p.stdout.split()
    if len(ids) > 1 or any(not JOB_ID.fullmatch(j) for j in ids):
        raise RuntimeError(f"Ambiguous qselect response for {record['name']}: {p.stdout.strip()}")
    if ids:
        record["job_id"] = ids[0]
    else:
        record["ended"] = True


def _dispatch(root, repo, commit, lanes, directory):
    path = directory / "submission.json"
    logs = directory / "logs"
    logs.mkdir(exist_ok=True)
    order = list(seeds())
    if order[:len(CONTROL_SEEDS)] != list(CONTROL_SEEDS) or len(order) != len(set(order)):
        raise ValueError("Invalid seed protocol or control ordering")
    script = subprocess.run(["git", "-C", str(repo), "show", f"{commit}:{PBS_SCRIPT}"],
                            check=True, text=True, capture_output=True).stdout
    manifest = (json.loads(path.read_text()) if path.exists() else
                dict(commit=commit, lanes=lanes, attempts=[]))
    if manifest["commit"] != commit:
        raise ValueError("Submission manifest belongs to another commit")
    attempts = manifest["attempts"]
    active = {}
    for record in attempts:
        if record.get("ended"):
            continue
        if not record.get("job_id"):
            _recover(record)
        job = record.get("job_id")
        if job and _live(job):
            active[record["seed"]] = job
        else:
            record["ended"] = True
    # Each chain has a single live tail. When resizing, join prior work to a
    # barrier so that the next generation never overtakes the old chains.
    tails = [[] for _ in range(lanes)]
    for record in attempts:
        if not record.get("ended"):
            lane = record["lane"] % lanes
            for parent in record["depends_on"]:
                if parent in tails[lane]:
                    tails[lane].remove(parent)
            tails[lane].append(record["job_id"])
    live_ids = set(active.values())
    barrier = [j for j in manifest.get("prior_lane_tails", []) if j in live_ids]
    if manifest["lanes"] != lanes:
        barrier = list(dict.fromkeys(j for group in tails for j in group))
    manifest["prior_lane_tails"] = barrier
    manifest["lanes"] = lanes
    _save(path, manifest)
    counts = dict(submitted=0, active=0, complete=0)
    for i, seed in enumerate(order):
        if seed_finished(root, commit, seed):
            counts["complete"] += 1
            continue
        if seed in active:
            counts["active"] += 1
            continue
        lane = i % lanes
        number = 1 + sum(a["seed"] == seed for a in attempts)
        token = hashlib.sha256(f"{directory}\n{seed}\n{number}".encode()).hexdigest()[:13]
        log = logs / f"seed{seed}.attempt{number:03d}.log"
        deps = [job for job in dict.fromkeys(tails[lane] + barrier) if _live(job)]
        record = dict(seed=seed, attempt=number, lane=lane, name=f"pc{token}",
                      depends_on=deps, log=str(log))
        # PBS job names and log files are unique across invocations. Persist
        # the name first so an interrupted submission can be recovered by name.
        attempts.append(record)
        _save(path, manifest)
        values = dict(PC_COMMIT=commit, PC_SEED=str(seed), PC_METHOD=METHOD,
                      PC_VALIDATION_ROOT=str(root), PC_CAMPAIGN_REPORT="1")
        if os.environ.get("PC_LATE_PARENT"):
            values["PC_LATE_PARENT"] = os.environ["PC_LATE_PARENT"]
        command = ["qsub", "-N", record["name"], "-o", str(log), "-v", ",".join(values)]
        while True:
            deps = record["depends_on"]
            after = ["-W", "depend=afterany:" + ":".join(deps)] if deps else []
            p = _pbs(command + after, input=script, cwd=repo, env={**os.environ, **values})
            if p.returncode == 0:
                job = p.stdout.strip()
                break
            if deps:
                alive = [job for job in deps if _live(job)]
                if len(alive) < len(deps):
                    # A removed dependency can race with qsub. Check for an
                    # already accepted job if the server response was lost.
                    _recover(record)
                    if record.get("job_id"):
                        job = record["job_id"]
                        break
                    record.pop("ended", None)
                    record["depends_on"] = alive
                    _save(path, manifest)
                    continue
            # Network/server errors can leave delivery uncertain. On retry we
            # query this unique PBS name before deciding whether to resubmit.
            raise RuntimeError(f"qsub failed for seed {seed}: {p.stderr.strip()}")
        if not JOB_ID.fullmatch(job):
            raise RuntimeError(f"Unexpected qsub response for seed {seed}: {job!r}")
        record["job_id"] = job
        _save(path, manifest)
        tails[lane] = [job]
        counts["submitted"] += 1
        print(f"seed={seed} job={job} log={log}", flush=True)
    print(" ".join(f"{k}={v}" for k,v in counts.items()))
    return 0


def submit(root: Path, repo: Path, commit: str, lanes: int = 4) -> int:
    if type(lanes) is not int or lanes < 1 or not re.fullmatch(r"[0-9a-f]{40}", commit):
        raise ValueError("Expected a positive lane count and full commit SHA")
    root, repo = root.resolve(), repo.resolve()
    directory = root / "campaigns" / commit
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "submit.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as e:
            raise RuntimeError(f"Another submitter is already active in {directory}") from e
        return _dispatch(root, repo, commit, lanes, directory)
