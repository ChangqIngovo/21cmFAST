"""Cancel the registered jobs of one spatial campaign, preserving its scientific outputs."""

import getpass
import json
import re
import sys
import tempfile
import time
from pathlib import Path

from research.pc_transfer_emulator.gadi_campaign.submit import JOB_ID, _pbs

from . import island_distilled_gadi as gadi
from . import island_reference_pbs as refs

_FINISHED = {"C", "F", "X"}
_UNKNOWN = re.compile(
    r"^qstat:\s+Unknown Job Id(?:entifier)?\s+(\S+)\s*$", re.IGNORECASE
)


def _registered(output):
    """Read all attempts of the registered science tasks, including superseded ones."""
    cfg = gadi.data.read_result(output / "reference_plan.json")
    spec = {
        key: Path(cfg[key]) for key in ("study", "work", "previous", "fine", "coarse")
    }
    if (
        output.name != "spatial"
        or spec["work"].name != gadi.PARENT
        or spec["previous"].name != gadi.REFERENCE
    ):
        raise ValueError(f"Expected a registered full spatial validation at {output}")
    manifest = output / "campaign.json"
    if manifest.exists():
        full = gadi.data.read_result(manifest)
        if (
            not full.get("spatial")
            or not full.get("multi_epoch")
            or full["revision"] != output.parent.name
            or Path(full["trained"]) != output / "train"
            or any(Path(full[k]) != p for k, p in spec.items())
        ):
            raise ValueError(
                f"Spatial reset would use incompatible manifests at {output}"
            )

    fields = list(gadi.cases(True))
    names = {gadi.case_id(case) for case in fields} | {
        gadi.task_id(case) for case in fields
    }
    names.update(("adopt", "reference_manifest", "report", "fit"))
    v3_tasks = {
        refs.v3._name(task)
        for phase in refs.v3._plan("history", refs.v3.data.HISTORY_SEEDS)
        for task in phase
        if task[0] in ("transport", "fit", "validate", "controlled", "lock", "native")
    }
    paths = {f"{arm}_{p}" for arm in refs.v3.data.ARMS for p in refs.paths.path.PERIODS}

    # Other studies can use these same reference directories. Select the exact
    # task families used by the full spatial graph and check PBS consumers below.
    registries = [
        (output, "successor_jobs", names),
        (output / "train", "successor_jobs", set()),
        (
            spec["study"],
            "jobs",
            {*refs.original.STUDY_CASES, refs.original.FOCUS_CASE, "report"},
        ),
        (spec["work"], "jobs", v3_tasks),
        (spec["previous"], "successor_jobs", {"fit"}),
        (spec["fine"], "jobs", paths),
        (spec["coarse"], "successor_jobs", {p + "_d384" for p in paths}),
    ]
    registered = {}
    for owner, registry, allowed in registries:
        path = owner / (registry + ".json")
        if not path.is_file():
            continue
        for task, attempts in json.loads(path.read_text()).items():
            if not (
                task in allowed
                or (owner == output and re.fullmatch(r"report_join_\d+_\d+", task))
                or (owner == output / "train" and task.startswith("standalone_"))
            ):
                continue
            for n, row in enumerate(attempts, start=1):
                log = str(owner / "logs" / f"{task}.{n}.log")
                if row.get("log") != log or row["name"] in registered:
                    raise ValueError(f"Ambiguous PBS attempt for {task} at {path}")
                registered[row["name"]] = {**row, "task": task, "log": log}
    if any(
        row.get("job_id") and not JOB_ID.fullmatch(row["job_id"])
        for row in registered.values()
    ):
        raise ValueError("A registered campaign job has an invalid PBS ID")
    if not registered:
        raise ValueError(f"No registered PBS attempts at {output}")
    return registered


def _query(ids):
    """Collect PBS attributes; tolerate only explicitly unknown job identifiers."""
    jobs = {}
    ids = sorted(set(ids))
    if any(not JOB_ID.fullmatch(re.sub(r"^(\d+)\[\d*\]", r"\1", i)) for i in ids):
        raise ValueError("Invalid registered PBS job ID")
    for first in range(0, len(ids), 48):
        chunk = ids[first : first + 48]
        proc = _pbs(["qstat", "-xf", "-F", "json", *chunk])
        unknown = set()
        if proc.returncode:
            for line in proc.stderr.strip().splitlines():
                match = _UNKNOWN.fullmatch(line)
                if not match or match[1] not in chunk:
                    raise RuntimeError(
                        f"qstat could not verify the queue: {proc.stderr.strip()}"
                    )
                unknown.add(match[1])
            if not unknown:
                raise RuntimeError("qstat failed without an unknown-job confirmation")
        if set(chunk) == unknown:
            continue
        records = json.loads(proc.stdout)["Jobs"]
        if set(records) != set(chunk) - unknown or any(
            not row.get("job_state") for row in records.values()
        ):
            raise RuntimeError(
                "Incomplete qstat response; cannot verify PBS job states"
            )
        jobs.update(records)
    return jobs


def _inventory(attempts, user):
    available = _pbs(["qselect", "-u", user])
    if available.returncode:
        raise RuntimeError(f"qselect failed: {available.stderr.strip()}")
    known = {row["job_id"]: name for name, row in attempts.items() if row.get("job_id")}
    if len(known) != sum(bool(row.get("job_id")) for row in attempts.values()):
        raise ValueError("Multiple registered attempts claim the same PBS job ID")
    jobs = _query(set(available.stdout.split()) | set(known))
    matched = {}
    recovered = set()
    for jid, job in jobs.items():
        name = job.get("Job_Name")
        if jid not in known and name not in attempts:
            continue
        row = attempts.get(name)
        if (
            not row
            or name in recovered
            or known.get(jid, name) != name
            or row.get("job_id", jid) != jid
            or job.get("Job_Owner", "").split("@")[0] != user
            or job.get("Output_Path", "").split(":", 1)[-1] != row["log"]
        ):
            raise RuntimeError(f"PBS name, user or output path mismatch for {jid}")
        matched[jid] = row
        recovered.add(name)
    return jobs, matched


def _children(jobs, matched):
    """Include external consumers and PBS reverse dependencies when planning deletion."""
    children = {
        jid: set() for jid in matched if jobs[jid]["job_state"] not in _FINISHED
    }
    for jid, job in jobs.items():
        if job["job_state"] in _FINISHED:
            continue
        for clause in job.get("depend", "").split(","):
            kind, *peers = clause.split(":")
            for token in peers:
                peer = token.split("@")[0]
                if kind.startswith("after") and peer in children:
                    children[peer].add(jid)
                if (
                    kind.startswith("before")
                    and jid in children
                    and jobs.get(peer, {}).get("job_state") not in _FINISHED
                ):
                    children[jid].add(peer)
        for parent in matched.get(jid, {}).get("dependencies", []):
            if parent in children:
                children[parent].add(jid)
    return children


def _layers(children):
    """Remove consumers before producers to avoid new dependency deletion cascades."""
    remaining = set(children)
    kept = set()
    while more := {jid for jid in remaining if children[jid] - remaining}:
        kept.update(more)
        remaining -= more
    layers = []
    while remaining:
        ready = {jid for jid in remaining if not (children[jid] & remaining)}
        if not ready:
            raise RuntimeError(
                "PBS dependency cycle; cannot order campaign cancellation"
            )
        layers.append(sorted(ready))
        remaining -= ready
    return layers, kept


def _cancel(ids):
    """Wait until every job in this consumer layer has actually left the active queue."""
    # Reconcile races with normal completion, dependency deletion or another qdel.
    mail_option = ["-Wsuppress_email=-1"]
    for start in range(0, len(ids), 48):
        group = ids[start : start + 48]
        proc = _pbs(["qdel", *mail_option, *group])
        if (
            proc.returncode
            and mail_option
            and re.search(
                r"invalid (?:option|usage)|illegal option|unrecognized option|^usage: qdel",
                proc.stderr,
                re.IGNORECASE | re.MULTILINE,
            )
        ):
            # Older clients can reject the option before contacting the server.
            # Keep the consumer-first ordering when using ordinary owner deletion.
            mail_option = []
            proc = _pbs(["qdel", *group])
        if proc.returncode:
            # A mixed batch can contain one finished job and several successful
            # deletion requests still transitioning out of R. Poll those below.
            errors = proc.stderr.strip().splitlines()
            if errors and all(
                re.search(
                    r"Unknown Job Id|Job has finished|Request invalid for state of job",
                    line,
                    re.IGNORECASE,
                )
                for line in errors
            ):
                continue
            active = [
                jid
                for jid, row in _query(group).items()
                if row["job_state"] not in _FINISHED | {"E"}
            ]
            if active:
                raise RuntimeError(f"qdel failed for {active}: {proc.stderr.strip()}")
    until = time.monotonic() + 300
    pending = ids
    while pending:
        pending = [
            jid
            for jid, row in _query(pending).items()
            if row["job_state"] not in _FINISHED
        ]
        if pending:
            if time.monotonic() >= until:
                raise RuntimeError(
                    f"PBS has not finished deleting {pending}; restart paused"
                )
            time.sleep(3)


def cancel_campaign(output: Path) -> Path:
    """Record evidence and cancel every active campaign attempt with no outside consumer."""
    output = output.resolve()
    attempts = _registered(output)
    jobs, matched = _inventory(attempts, getpass.getuser())
    layers, retained = _layers(_children(jobs, matched))
    failures = []
    for jid, row in matched.items():
        state = jobs[jid]
        if state["job_state"] in _FINISHED and str(state.get("Exit_status")) != "0":
            failures.append(
                {
                    "job_id": jid,
                    "task": row["task"],
                    "log": row["log"],
                    "state": state["job_state"],
                    "Exit_status": state.get("Exit_status"),
                    "comment": state.get("comment"),
                    "started": state.get("stime"),
                    "walltime": state.get("resources_used", {}).get("walltime"),
                }
            )
    document = {
        "failures": failures,
        "cancelled_candidates": {
            jid: matched[jid]["task"] for layer in layers for jid in layer
        },
        "retained_for_other_jobs": sorted(retained),
    }
    with tempfile.NamedTemporaryFile(
        mode="w", prefix="pbs_reset_", suffix=".json", dir=output, delete=False
    ) as stream:
        json.dump(document, stream, indent=2)
        stream.write("\n")
        evidence = Path(stream.name)
    sys.stdout.write(
        f"PBS recovery record: {evidence}. Found {len(failures)} earlier terminal attempts without a successful exit.\n"
    )
    for layer in layers:
        _cancel(layer)
    sys.stdout.write(
        f"Verified {sum(len(layer) for layer in layers)} cancellations or completions; retained {len(retained)} jobs serving other consumers.\n"
    )
    return evidence
