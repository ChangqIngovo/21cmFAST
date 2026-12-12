"""Dispatch independent PBS workers only after their registered inputs are ready."""

import json
import re
import sys
import time
from contextvars import ContextVar
from pathlib import Path

from research.pc_transfer_emulator.gadi_campaign.submit import _pbs, _recover, _save

# The usual planner remains authoritative for scientific prerequisites and receipts.
# A pending marker propagates through its existing dependency lists, never into qsub.
CURRENT = ContextVar("spatial_recovery_wave", default=None)
PENDING = "waiting-for-receipt"
MAX_WORKERS = 32
POLL_SECONDS = 600


def _family(worker, name):
    if re.match(
        r"(history|primary|validation|historical)_\d+_(rising|falling)_z", name
    ):
        kind = "score_" + name.split("_")[0]
    elif name.startswith("standalone_"):
        kind = "_".join(name.split("_")[:2])
    elif re.match(r"seed\d+_z|^(falling|rising)_\d", name):
        order = re.search(r"_d(\d+)$", name)
        kind = "transport_" + (order[1] if order else "1536")
    else:
        kind = name.split("_")[0]
    return f"{Path(worker).name}/{kind}"


class Wave:
    """Limit outstanding work and test one job per executable/task family first."""

    def __init__(self, path, state):
        self.path = path
        self.mail_args = ["-m", "n"] if path.parent.name == "competition-search" else []
        self.state = state
        self.probe = True
        self.needed = None

    def permit(self, owner, name, deps, worker):
        """Only dispatch candidates whose input workers have already published receipts."""
        if any(deps):
            return False
        key = str(owner / name)
        if self.needed is not None:
            self.needed.add(key)
            return False
        done = self.state["finished"].get(key)
        if done:
            raise RuntimeError(
                f"{name} has no required output after PBS {done['job'] or done['pbs_name']} "
                f"({done['outcome']}). Inspect {done['log']}"
            )
        if self.probe:
            return False
        active = self.state["active"]
        if key in active:
            return True
        family = _family(worker, name)
        if family not in self.state["verified_families"] and any(
            row["family"] == family for row in active.values()
        ):
            return False
        return len(active) < MAX_WORKERS

    def reserve(self, owner, name, worker, registry, attempt):
        """Record the unique PBS name before qsub so an interrupted reply is recoverable."""
        self.state["active"][str(owner / name)] = {
            "job": None,
            "pbs_name": attempt["name"],
            "registry": str(registry),
            "log": attempt["log"],
            "family": _family(worker, name),
        }
        _save(self.path, self.state)

    def record(self, owner, name, worker, job, log):
        """Persist each accepted ID so a detached controller can reconnect."""
        self.state["active"][str(owner / name)] = {
            "job": job,
            "log": str(log),
            "family": _family(worker, name),
        }
        _save(self.path, self.state)


def _states(ids):
    """Query a bounded group of this campaign's IDs in one server request."""
    run = _pbs(["qstat", "-xf", "-F", "json", *ids])
    unknown = set()
    for line in run.stderr.splitlines():
        match = re.search(
            r"Unknown Job Id(?:entifier)?\s+(\d+\.[\w.-]+)", line, re.IGNORECASE
        )
        if not match:
            raise RuntimeError(f"Cannot reconcile PBS history: {line}")
        unknown.add(match[1])
    if run.returncode and not unknown:
        raise RuntimeError(
            f"qstat failed with exit {run.returncode}: {run.stdout[:300]}"
        )
    listed = json.loads(run.stdout).get("Jobs", {}) if run.stdout.strip() else {}
    if set(listed) | unknown != set(ids):
        raise RuntimeError(
            f"Incomplete qstat response for {sorted(set(ids) - listed.keys() - unknown)}"
        )
    return {**listed, **dict.fromkeys(unknown)}


def _wait(wave, sleep):
    active = wave.state["active"]
    while active:
        for key, row in active.items():
            if row["job"] is not None:
                continue
            attempts = json.loads(Path(row["registry"]).read_text())[Path(key).name]
            attempt = next(a.copy() for a in attempts if a["name"] == row["pbs_name"])
            if not attempt.get("job_id"):
                _recover(attempt)
            row["job"] = attempt.get("job_id")
        ids = [row["job"] for row in active.values() if row["job"]]
        states = _states(ids) if ids else {}
        incomplete_exit = False
        for key, row in list(active.items()):
            job = states.get(row["job"])
            if job is None:
                outcome = "history expired" if row["job"] else "qsub reply missing"
            else:
                status = job["job_state"]
                if status not in ("F", "C", "X"):
                    continue
                outcome = (
                    f"state {status}, exit {job.get('Exit_status', 'unavailable')}"
                )
                if status in ("F", "C") and str(job.get("Exit_status")) == "0":
                    outcome = "exit 0"
            incomplete_exit |= outcome != "exit 0"
            wave.state["finished"][key] = {**row, "outcome": outcome}
            del active[key]
        _save(wave.path, wave.state)
        if incomplete_exit:
            return
        if active:
            sleep(POLL_SECONDS)


def retry_geometry(args, output, *, planner=None, sleep=time.sleep):
    """Explicitly retry missing receipts once, under the existing controller lock.

    Finish reconciling the entire previous wave before probing. A failed exit
    with a remaining receipt is ambiguous and stays blocked. The normal launch
    path checks the shared task registry for a live job again before qsub.
    """
    from .island_pbs_submit import _output, submit

    path = output / "recovery_state.json"
    action = "response-retry" if getattr(args, "response", False) else "geometry-retry"
    if getattr(args, "competition", False):
        action = (
            "competition-search-retry"
            if getattr(args, "graph_search", False)
            else "competition-retry"
        )
    if not (
        getattr(args, "retry_geometry", False)
        and getattr(args, "geometry", False)
        and args.action == "spatial-candidate"
        and output == _output(args).resolve()
        and path.is_file()
    ):
        raise ValueError(f"{action} requires an existing {output.name} campaign")
    state = json.loads(path.read_text())
    if state["phase"] != "stopped":
        raise ValueError(f"Use {action} only after a stopped campaign")
    wave = Wave(path, state)
    while state["active"]:
        _wait(wave, sleep)
    wave.needed = set()
    token = CURRENT.set(wave)
    try:
        (planner or submit)(args)
    finally:
        CURRENT.reset(token)
    finished = state["finished"]
    for key, row in finished.items():
        if row["outcome"] != "exit 0" and key not in wave.needed:
            raise RuntimeError(
                f"{Path(key).name} failed with a receipt or is no longer requested. "
                f"Inspect {row['log']} before retrying."
            )
    targets = sorted(wave.needed.intersection(finished))
    state.setdefault("retry_history", []).append(
        {
            "error": state.pop("error", None),
            "attempts": {key: finished.pop(key) for key in targets},
        }
    )
    state["phase"] = "planning"
    _save(path, state)
    return recover(args, output, planner=planner, sleep=sleep)


def recover(args, output, *, planner=None, sleep=time.sleep):
    """Monitor metadata and submit successive PBS waves under the caller's controller lock."""
    from .island_pbs_submit import submit

    plan = planner or submit
    path = output / "recovery_state.json"
    output.mkdir(parents=True, exist_ok=True)
    state = (
        json.loads(path.read_text())
        if path.exists()
        else {
            "active": {},
            "finished": {},
            "verified_families": [],
            "phase": "planning",
        }
    )
    wave = Wave(path, state)
    token = CURRENT.set(wave)
    try:
        while True:
            if state["active"] and state["phase"] != "stopped":
                _wait(wave, sleep)
            # A worker can publish its receipt and subsequently fail in teardown.
            # Keep the paired trial closed on a failed or unconfirmed PBS exit.
            if getattr(args, "action", None) == "spatial-candidate":
                for key, row in state["finished"].items():
                    if row["outcome"] != "exit 0":
                        raise RuntimeError(
                            f"{Path(key).name} failed PBS verification "
                            f"({row['outcome']}). Inspect {row['log']}"
                        )
            # Probe the same planner without qsub. A finished task still requested by
            # the planner has no valid receipt, even when PBS reported a successful exit.
            wave.probe = True
            last, result = plan(args)
            passed = {
                row["family"]
                for row in state["finished"].values()
                if row["outcome"] == "exit 0"
            }
            state["verified_families"] = sorted(passed)
            state.pop("error", None)
            if state["active"]:
                state["phase"] = "waiting"
                continue
            if last is None:
                state["phase"] = "complete"
                _save(path, state)
                return None, result
            wave.probe = False
            state["phase"] = "submitting"
            _save(path, state)
            last, result = plan(args)
            if last is None and not state["active"]:
                # A valid external worker may have finished during the preceding probe.
                continue
            if not state["active"]:
                raise RuntimeError("Missing campaign inputs but no eligible PBS worker")
            state["phase"] = "waiting"
            _save(path, state)
            sys.stdout.write(
                f"PBS wave: {len(state['active'])} jobs. Progress: {path}\n"
            )
            sys.stdout.flush()
    except Exception as error:
        state.update(phase="stopped", error=str(error))
        _save(path, state)
        raise
    finally:
        CURRENT.reset(token)
