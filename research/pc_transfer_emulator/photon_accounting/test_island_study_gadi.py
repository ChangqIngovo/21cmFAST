"""Check PBS submission, retries and dependency handling for the neutral-island study."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from . import island_study_gadi as scheduler


def test_submit_resume_and_replace_dependency(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Submit once, reuse live workers, and replace a report waiting on a failed job."""
    work = tmp_path / ("a" * 40)
    design = {"commit": work.name, "parent": str(tmp_path), "cases": ["one", "two"]}
    calls = []
    finished = set()
    completed = set()

    def qsub(argv: list[str], **kwargs: dict) -> SimpleNamespace:
        calls.append((argv, kwargs))
        return SimpleNamespace(stdout=f"{len(calls)}.gadi-pbs", stderr="", returncode=0)

    def current(attempt: dict) -> str | None:
        job = attempt.get("job_id")
        return job if job not in finished else None

    monkeypatch.setattr(scheduler, "_pbs", qsub)
    monkeypatch.setattr(scheduler, "current_job", current)
    monkeypatch.setattr(scheduler, "_complete", lambda _, name: name in completed)
    monkeypatch.setattr(scheduler.subprocess, "check_output", lambda *a, **kw: "PBS")
    assert scheduler._dispatch(tmp_path, work, design) == {
        "one": "1.gadi-pbs",
        "two": "2.gadi-pbs",
        "report": "3.gadi-pbs",
    }
    assert len(calls) == 3
    assert calls[2][0][-1] == "depend=afterany:1.gadi-pbs:2.gadi-pbs"
    assert scheduler._dispatch(tmp_path, work, design) == {
        "one": "1.gadi-pbs",
        "two": "2.gadi-pbs",
        "report": "3.gadi-pbs",
    }
    assert len(calls) == 3
    completed.add("one")
    finished.update(["1.gadi-pbs", "2.gadi-pbs"])
    assert scheduler._dispatch(tmp_path, work, design) == {
        "two": "4.gadi-pbs",
        "report": "5.gadi-pbs",
    }
    assert len(calls) == 5
    assert calls[4][0][-1] == "depend=afterany:4.gadi-pbs"
    assert len(json.loads((work / "jobs.json").read_text())["one"]) == 1
    completed.update(["two", "report"])
    assert scheduler._dispatch(tmp_path, work, design) == {}
    assert len(calls) == 5
    with pytest.raises(ValueError, match="manifest"):
        scheduler._dispatch(tmp_path, work, dict(design, parent="different"))


def test_schedule_original_pins_archive_and_requires_no_watcher(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Resume from the pinned angular archive and return a PBS report dependency."""
    from .island_revision_gadi import STUDY_COMMIT

    study = tmp_path / STUDY_COMMIT
    study.mkdir()
    runtime, angular = tmp_path / "runtime", tmp_path / "angular"
    design = {
        "commit": study.name,
        "parent": str(runtime),
        "angular": str(angular),
        "cases": [],
    }
    calls = []
    monkeypatch.setattr(
        scheduler, "_design", lambda w, a: calls.append((w, a)) or design
    )
    monkeypatch.setattr(scheduler, "_dispatch", lambda *args: {"report": "42.gadi-pbs"})
    assert scheduler.schedule_original(tmp_path, study, angular, runtime) == [
        "42.gadi-pbs"
    ]
    (study / "campaign.json").write_text(json.dumps(design))
    assert scheduler.schedule_original(
        tmp_path, study, tmp_path / "other", runtime
    ) == ["42.gadi-pbs"]
    assert calls == [(study, angular), (study, angular)]
    (study / "summary.json").write_text(json.dumps({"complete": True}))
    assert scheduler.schedule_original(tmp_path, study, angular, runtime) == []
    with pytest.raises(ValueError, match="runtime"):
        scheduler.schedule_original(tmp_path, study, angular, tmp_path / "other")


def test_complete_summary_does_not_hide_missing_original_field(tmp_path, monkeypatch):
    """Recover one missing producer and preserve the dependency for legacy callers."""
    from . import island_v3_gadi_data as data
    from .island_revision_gadi import STUDY_COMMIT

    study = tmp_path / STUDY_COMMIT
    study.mkdir()
    runtime, angular = tmp_path / "runtime", tmp_path / "angular"
    focus = scheduler.FOCUS_CASE
    original = next(t for t, args in scheduler.STUDY_CASES.items() if args[-1] == 384)
    design = {
        "commit": study.name,
        "parent": str(runtime),
        "angular": str(angular),
        "cases": [focus, original],
    }
    (study / "campaign.json").write_text(json.dumps(design))
    (study / "summary.json").write_text(json.dumps({"complete": True}))
    folder = study / focus
    folder.mkdir()
    (folder / "result.json").write_text(
        json.dumps(data.signed({"identity": {"commit": study.name, "case": focus}}))
    )
    (folder / "core.npz").touch()
    checkpoint = folder / "checkpoint.npz"
    with pytest.raises(FileNotFoundError) as err:
        scheduler.schedule_original_cases(tmp_path, study, angular, runtime)
    assert str(checkpoint) in str(err.value)
    checkpoint.touch()
    monkeypatch.setattr(scheduler, "_design", lambda *a: design)
    monkeypatch.setattr(scheduler.subprocess, "check_output", lambda *a, **kw: "PBS")
    monkeypatch.setattr(
        scheduler,
        "_pbs",
        lambda *a, **kw: SimpleNamespace(stdout="1.gadi-pbs", stderr="", returncode=0),
    )
    monkeypatch.setattr(scheduler, "current_job", lambda record: record["job_id"])
    assert scheduler.schedule_original_cases(tmp_path, study, angular, runtime) == {
        original: "1.gadi-pbs"
    }
    assert scheduler.schedule_original(tmp_path, study, angular, runtime) == [
        "1.gadi-pbs"
    ]
    assert list(json.loads((study / "jobs.json").read_text())) == [original]


def test_matched_native_recovery_uses_the_384_case(tmp_path):
    """Regenerate an absent matched field once and identify incomplete archive contents."""
    from . import island_v3_gadi_data as data

    name, (seed, z, arm, _) = next(
        (name, case) for name, case in scheduler.STUDY_CASES.items() if case[3] == 96
    )
    names = (name, data.prior.prospective_name(seed, arm, 384))
    for name in names:
        folder = tmp_path / name
        folder.mkdir()
        (folder / "result.json").write_text(
            json.dumps(
                data.signed({"identity": {"case": name, "commit": tmp_path.name}})
            )
        )
        (folder / "core.npz").touch()
        (folder / "checkpoint.npz").touch()
    assert [scheduler._complete(tmp_path, name) for name in names] == [True, False]
    matched = (
        tmp_path / "prospective" / "native" / f"fid_{arm}" / f"seed{seed}" / f"z{z:g}"
    )
    matched.mkdir(parents=True)
    for filename in ("match.json", "stock_receipt.json"):
        (matched / filename).touch()
    with pytest.raises(FileNotFoundError) as err:
        scheduler._complete(tmp_path, names[1])
    assert str(matched / "native.npz") in str(err.value)
    (matched / "native.npz").touch()
    assert all(scheduler._complete(tmp_path, name) for name in names)


def test_worker_stage_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recover the fixed-island result immediately and gate fitting on every receipt."""
    from . import island_convergence

    terminal = scheduler.FOCUS_CASE
    fresh = next(iter(scheduler.STUDY_CASES))
    archive = tmp_path / "angular"
    design = {
        "commit": tmp_path.name,
        "angular": str(archive),
        "matched": str(tmp_path / "matched"),
        "cases": [terminal, *scheduler.STUDY_CASES],
    }
    (tmp_path / "campaign.json").write_text(json.dumps(design))
    calls = []
    monkeypatch.setattr(scheduler, "run_case", lambda *args: calls.append(args))
    monkeypatch.setattr(scheduler, "run_prospective", lambda *args: calls.append(args))
    monkeypatch.setattr(
        island_convergence, "write_convergence", lambda *args: calls.append(args)
    )
    scheduler._worker(tmp_path, terminal, 32)
    scheduler._worker(tmp_path, fresh, 32)
    assert calls == [
        (tmp_path, tmp_path / "matched", terminal, 32),
        (tmp_path, archive, [terminal]),
        (tmp_path, fresh, 32),
    ]
    with pytest.raises(SystemExit, match="Pending transport cases"):
        scheduler._worker(tmp_path, "report", 32)
