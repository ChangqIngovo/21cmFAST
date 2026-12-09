"""Exercise archived-label submission, pinned parent bootstrap and duplicate-job recovery."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from . import island_revision_gadi as rev


def test_existing_study_submits_one_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Submit one analysis, reattach, and retry once the original report completes."""
    study = tmp_path / "old" / rev.STUDY_COMMIT
    output = tmp_path / "new" / ("a" * 40)
    study.mkdir(parents=True)
    parent = tmp_path / "runtime"
    (study / "campaign.json").write_text(
        json.dumps({"commit": study.name, "parent": str(parent)})
    )
    old_jobs = json.dumps({"report": [{"job_id": "17.gadi-pbs"}]})
    (study / "jobs.json").write_text(old_jobs)
    calls = []
    finished = set()

    def current(attempt: dict) -> str | None:
        job = attempt["job_id"]
        return None if job in finished else job

    def qsub(argv: list[str], **kwargs: dict) -> SimpleNamespace:
        calls.append((argv, kwargs))
        return SimpleNamespace(
            returncode=0, stdout=f"{20 + len(calls)}.gadi-pbs", stderr=""
        )

    monkeypatch.setattr(rev, "current_job", current)
    monkeypatch.setattr(rev, "_pbs", qsub)
    monkeypatch.setattr(
        rev.subprocess, "check_output", lambda *a, **kw: "archived PBS script"
    )
    assert rev._submit(tmp_path, study, output) == "21.gadi-pbs"
    assert calls[0][0][-1] == "depend=afterany:17.gadi-pbs"
    assert calls[0][1]["input"] == "archived PBS script"
    assert calls[0][1]["env"]["PC_REVISION_PARENT"] == str(parent)
    assert rev._submit(tmp_path, study, output) == "21.gadi-pbs"
    assert len(calls) == 1
    finished.update(["17.gadi-pbs", "21.gadi-pbs"])
    with pytest.raises(RuntimeError, match="start"):
        rev._submit(tmp_path, study, output)
    (study / "summary.json").write_text('{"complete":true}')
    assert rev._submit(tmp_path, study, output) == "22.gadi-pbs"
    assert "-W" not in calls[1][0]
    (output / "summary.json").write_text('{"complete":true}')
    assert rev._submit(tmp_path, study, output) is None
    assert len(calls) == 2
    assert (study / "jobs.json").read_text() == old_jobs
    other = tmp_path / "elsewhere" / study.name
    other.mkdir(parents=True)
    (other / "campaign.json").write_bytes((study / "campaign.json").read_bytes())
    with pytest.raises(ValueError, match="another"):
        rev._submit(tmp_path, other, output)


def test_start_new_or_running_parent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Join an existing parent monitor and reuse its completed study."""
    study = tmp_path / rev.STUDY_COMMIT
    study.mkdir()
    angular = tmp_path / "angular"
    calls = []
    queued = []

    def watch(repo: Path, path: Path, design: dict) -> None:
        calls.append((repo, path, design))
        if len(calls) == 1:
            raise SystemExit(f"Another watch process is monitoring {path}")
        (study / "summary.json").write_text('{"complete":true}')

    monkeypatch.setattr(
        rev.old, "_dispatch", lambda *args, **kw: queued.append("parent")
    )
    monkeypatch.setattr(rev, "_submit", lambda *args: queued.append("revision"))
    monkeypatch.setattr(rev.old, "_watch", watch)
    monkeypatch.setattr(rev.old, "_design", lambda *args: {"commit": study.name})
    monkeypatch.setattr(rev.time, "sleep", lambda _: None)
    rev._finish_parent(tmp_path, study, angular, tmp_path / "output")
    assert calls == [(tmp_path, study, {"commit": study.name})] * 2
    rev._finish_parent(tmp_path, study, angular, tmp_path / "output")
    assert len(calls) == 2
    assert queued == ["parent", "revision"]


def test_parent_fault_and_worker_gate(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Report prior worker failures and reject incomplete or overlapping outputs."""
    study = tmp_path / "old" / rev.STUDY_COMMIT
    output = tmp_path / "revision" / ("f" * 40)
    study.mkdir(parents=True)
    output.mkdir(parents=True)
    design = {"commit": study.name, "parent": str(tmp_path), "angular": str(tmp_path)}
    (study / "campaign.json").write_text(json.dumps(design))
    (output / "campaign.json").write_text(json.dumps(rev._manifest(study, output)))
    monkeypatch.setattr(rev.old, "_design", lambda *args: design)

    def reject(*args: object, **kwargs: object) -> None:
        raise RuntimeError("No confirmed PBS walltime termination")

    monkeypatch.setattr(rev.old, "_dispatch", reject)
    with pytest.raises(RuntimeError, match="walltime"):
        rev._finish_parent(tmp_path, study, tmp_path, output)
    with pytest.raises(RuntimeError, match="incomplete"):
        rev._worker(study, output, 32)
    with pytest.raises(ValueError, match="overlap"):
        rev._manifest(study, study)
