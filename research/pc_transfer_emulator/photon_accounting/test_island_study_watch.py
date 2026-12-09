"""Check PBS termination evidence and resumable dose progress before automated retries."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from . import island_study_gadi as gadi
from . import island_study_watch as watch
from .final_teacher_check import _checksum


def _checkpoint(work: Path, case: str, step: int) -> None:
    state = {"identity": {"commit": work.name, "case": case}, "completed": step}
    folder = work / case
    folder.mkdir(exist_ok=True)
    np.savez(
        folder / "checkpoint.npz",
        state=json.dumps({**state, "checksum": _checksum(state)}),
    )


def test_walltime_progress_and_report_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Only explicit walltime plus a newer dose (or a report waiting for data) is retried."""
    _checkpoint(tmp_path, "field", 4)
    log = tmp_path / "field.log"
    attempt = {"job_id": "12.gadi-pbs", "starting_dose": 2, "log": str(log)}
    terminal = SimpleNamespace(returncode=0, stdout="job_state = F", stderr="")
    monkeypatch.setattr(watch, "_pbs", lambda *_: terminal)
    log.write_text("=>> PBS: job killed: walltime 86431 exceeded limit 86400\n")
    watch.require_restart(tmp_path, "field", attempt)
    with pytest.raises(RuntimeError, match="did not advance"):
        watch.require_restart(tmp_path, "field", dict(attempt, starting_dose=4))
    terminal.stdout = "comment = Job deleted by user"
    with pytest.raises(RuntimeError, match="cancellation"):
        watch.require_restart(tmp_path, "field", attempt)
    terminal.stdout = ""
    log.write_text("Traceback: model input differs\n")
    with pytest.raises(RuntimeError, match="No confirmed"):
        watch.require_restart(tmp_path, "field", attempt)
    log.write_text(
        "Pending transport cases: field. Inspect logs and repeat submit to resume.\n"
    )
    watch.require_restart(
        tmp_path, "report", dict(attempt, dependencies=["12.gadi-pbs"])
    )
    with pytest.raises(RuntimeError, match="Analysis stopped"):
        watch.require_restart(tmp_path, "report", attempt)


def test_monitor_until_actual_summary(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reuse live jobs, safely dispatch when PBS changes, and end on the final summary."""
    work = tmp_path / ("a" * 40)
    calls, polls = [], []
    sequence = iter(({"1", "2"}, {"2"}))
    monkeypatch.setattr(gadi, "queued_jobs", lambda: next(sequence))

    def dispatch(_repo: Path, root: Path, _design: dict, *, watching: bool) -> None:
        assert watching
        calls.append(True)
        (root / "jobs.json").write_text(
            json.dumps(
                {
                    "field": [{"job_id": "1.gadi-pbs"}],
                    "report": [{"job_id": "2.gadi-pbs"}],
                }
            )
        )

    def sleep(interval: int) -> None:
        assert interval == 300
        polls.append(True)
        if len(polls) == 3:
            (work / "summary.json").write_text('{"complete":true}')

    monkeypatch.setattr(gadi, "_dispatch", dispatch)
    monkeypatch.setattr(gadi.time, "sleep", sleep)
    gadi._watch(tmp_path, work, {"cases": ["field"]})
    assert len(calls) == 2
    assert len(polls) == 3


def test_cancelled_task_blocks_automatic_submission(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Report a previous cancellation even when a different task is also ready for retry."""
    work = tmp_path / ("b" * 40)
    work.mkdir()
    (work / "jobs.json").write_text(
        json.dumps(
            {
                "cancelled": [
                    {
                        "job_id": "1.gadi-pbs",
                        "name": "old",
                        "log": str(work / "old.log"),
                    }
                ]
            }
        )
    )
    monkeypatch.setattr(gadi, "current_job", lambda _: None)
    monkeypatch.setattr(
        watch,
        "_pbs",
        lambda *_: SimpleNamespace(
            returncode=0, stdout="comment = Job deleted by user", stderr=""
        ),
    )
    monkeypatch.setattr(gadi.subprocess, "check_output", lambda *a, **kw: "PBS")

    def no_submit(*args: object, **kwargs: object) -> None:
        pytest.fail("watch submitted work after a cancellation/unknown terminal state")

    monkeypatch.setattr(gadi, "_pbs", no_submit)
    with pytest.raises(RuntimeError, match=r"old\.log"):
        gadi._dispatch(
            tmp_path,
            work,
            {"commit": work.name, "parent": "/rt", "cases": ["new", "cancelled"]},
            watching=True,
        )


def test_poll_single_user_request(monkeypatch: pytest.MonkeyPatch) -> None:
    """One lightweight PBS call handles running jobs and unrelated arrays."""
    monkeypatch.setenv("USER", "fixture")

    def query(argv: list[str]) -> SimpleNamespace:
        assert argv == ["qselect", "-u", "fixture"]
        return SimpleNamespace(
            returncode=0, stdout="11.gadi-pbs\n12[].gadi-pbs\n", stderr=""
        )

    monkeypatch.setattr(watch, "_pbs", query)
    assert watch.queued_jobs() == {"11", "12"}
