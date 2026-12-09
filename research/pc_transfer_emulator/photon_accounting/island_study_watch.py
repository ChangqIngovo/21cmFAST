"""PBS and dose evidence used to resume a monitored neutral-island study."""

import json
import os
import re
from pathlib import Path

import numpy as np

from research.pc_transfer_emulator.budget_match.score import _checksum
from research.pc_transfer_emulator.gadi_campaign.submit import JOB_ID, _pbs


def completed_doses(work: Path, case: str) -> int:
    """Read progress from the signed state in a transport's atomic checkpoint."""
    checkpoint = work / case / "checkpoint.npz"
    if not checkpoint.exists():
        return 0
    with np.load(checkpoint, allow_pickle=False) as archive:
        state = json.loads(str(archive["state"]))
    seal = state.pop("checksum")
    ident = state["identity"]
    step = state["completed"]
    if (
        seal != _checksum(state)
        or ident["commit"] != work.name
        or ident["case"] != case
        or type(step) is not int
        or not 0 <= step <= 32
    ):
        raise ValueError(f"Invalid dose progress at {checkpoint}")
    return step


def queued_jobs() -> set[str]:
    """List this user's current jobs with one PBS request per monitoring interval."""
    run = _pbs(["qselect", "-u", os.environ["USER"]])
    if run.returncode:
        raise RuntimeError(f"Cannot query PBS queue: {run.stderr.strip()}")
    # Other jobs belonging to the user can be PBS job arrays.
    ids = [re.sub(r"\[[\d,:%-]*\]", "", token) for token in run.stdout.split()]
    if any(not JOB_ID.fullmatch(job) for job in ids):
        raise RuntimeError(f"Unexpected PBS queue response: {run.stdout.strip()}")
    return {job.split(".", 1)[0] for job in ids}


def require_restart(work: Path, task: str, attempt: dict) -> None:
    """Check a terminal job's reason and progress before authorizing another run."""
    log = Path(attempt["log"])
    job = attempt.get("job_id")
    stop = f"Watch stopped on {task} ({job or 'no PBS ID'}). Inspect {log}."
    if not job or not JOB_ID.fullmatch(job):
        raise RuntimeError(f"{stop} The terminal PBS job ID is unavailable.")
    tail = ""
    if log.is_file():
        with log.open("rb") as stream:
            stream.seek(max(0, log.stat().st_size - 131072))
            tail = stream.read().decode(errors="replace")
    history = _pbs(["qstat", "-xf", job])
    if history.returncode and not re.search(
        r"Unknown Job Id|Job has finished", history.stderr, re.IGNORECASE
    ):
        raise RuntimeError(
            f"{stop} Cannot query terminal PBS record: {history.stderr.strip()}"
        )
    evidence = history.stdout + "\n" + tail
    if re.search(
        r"\b(qdel|deleted by|cancelled by|canceled by|job deleted|job cancelled|job canceled)\b",
        evidence,
        re.IGNORECASE,
    ):
        raise RuntimeError(f"{stop} PBS reported a cancellation.")
    if task == "report":
        if attempt.get("dependencies") and re.search(
            r"^Pending transport cases: .+\. Inspect logs and repeat submit to resume\.$",
            tail,
            re.MULTILINE,
        ):
            return
        raise RuntimeError(
            f"{stop} Analysis stopped without a pending-input notification."
        )
    walltime = re.search(
        r"^(?:\s*(?:=>>?\s*)?PBS:\s*(?:job killed|job terminated)\s*:\s*walltime\b[^\n]*\bexceed(?:ed|s)\b|"
        r"\s*comment\s*=\s*Job (?:exceeded (?:its )?walltime|killed (?:for|due to) exceeding (?:its )?walltime))",
        evidence,
        re.IGNORECASE | re.MULTILINE,
    )
    if not walltime:
        raise RuntimeError(f"{stop} No confirmed PBS walltime termination.")
    start = attempt.get("starting_dose")
    now = completed_doses(work, task)
    if not isinstance(start, int) or now <= start:
        raise RuntimeError(
            f"{stop} Completed doses did not advance ({start} -> {now})."
        )
