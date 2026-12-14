"""Regression tests for independent, resumable Gadi validation workers."""

import json
import subprocess

import pytest

from . import island_validation_gadi as gadi


def test_design(monkeypatch, tmp_path):
    """Freeze physical coverage and give cached pairs first priority."""
    monkeypatch.setattr(gadi.data, "design", lambda _: {"parent": "test"})
    plan = gadi._design(tmp_path, "a" * 40)
    assert len(plan["physical"]) == 144
    assert len(set(plan["cases"])) == len(plan["cases"]) == 156
    assert len({v[1] for v in plan["physical"].values()}) == 48
    assert [plan["physical"][k][1] for k in plan["cases"][:3]] == [6.5] * 3
    assert {k.split("_")[0] for k in plan["cases"]} == {"L256", "sparse", "native"}


@pytest.fixture
def campaign(tmp_path):
    """Provide an initialized miniature queue."""
    work = tmp_path / ("a" * 40)
    plan = {
        "revision": work.name,
        "parent": str(tmp_path),
        "cases": ["a", "b", "c"],
        "physical": {},
    }
    gadi._init(work, plan)
    return work, plan


def test_submission(monkeypatch, campaign):
    """Avoid dependent jobs, duplicate launches and silent resubmission."""
    work, plan = campaign
    ids = []

    def fake(argv, **kwargs):
        assert argv[0] == "qsub"
        assert "-W" not in argv
        assert argv[argv.index("-m") + 1] == "n"
        assert kwargs["input"] == "script"
        job = f"{len(ids) + 1}.gadi-pbs"
        ids.append(job)
        return subprocess.CompletedProcess(argv, 0, job + "\n", "")

    monkeypatch.setattr(gadi, "_pbs", fake)
    monkeypatch.setattr(gadi, "_live", lambda _: True)
    assert gadi._dispatch(work, plan, 2, "script") == 2
    assert gadi._dispatch(work, plan, 2, "script") == 2
    assert len(ids) == 2
    monkeypatch.setattr(gadi, "_live", lambda _: False)
    with pytest.raises(RuntimeError, match="receipt"):
        gadi._dispatch(work, plan, 2, "script")
    assert len(ids) == 2


def test_uncertain_submission_fails_closed(monkeypatch, campaign):
    """Do not submit twice across interrupted qsub calls."""
    work, plan = campaign
    calls = []

    def fake(argv, **kwargs):
        calls.append(argv[0])
        if argv[0] == "qsub":
            raise subprocess.TimeoutExpired(argv, 60)
        return subprocess.CompletedProcess(argv, 0, "", "")

    monkeypatch.setattr(gadi, "_pbs", fake)
    with pytest.raises(subprocess.TimeoutExpired):
        gadi._dispatch(work, plan, 2, "script")
    with pytest.raises(RuntimeError, match="uncertain"):
        gadi._dispatch(work, plan, 2, "script")
    assert calls == ["qsub", "qselect"]


def test_worker_lease_and_results(monkeypatch, campaign):
    """Skip held or complete cases, retaining negative scientific results."""
    work, plan = campaign
    seen = []

    def fake(work, plan, case, threads):
        seen.append(case)
        return {"case": case, "passed": False}

    monkeypatch.setattr(gadi, "_execute", fake)
    monkeypatch.setattr(gadi, "_publish", lambda *_: None)
    with gadi._lock(work / "locks" / "b", wait=False):
        gadi._worker(work, plan, "pc1", 32)
        assert seen == ["a", "c"]
    gadi._worker(work, plan, "pc2", 32)
    assert seen == ["a", "c", "b"]
    assert (
        json.loads((work / "results" / "b.json").read_text())["revision"] == work.name
    )
    assert gadi._dispatch(work, plan, 2, "script") == 0


def test_failed_task_stops_pool(monkeypatch, campaign):
    """Persist the first execution failure before stopping admissions."""
    work, plan = campaign

    def fail(*args):
        raise ValueError("stale archive")

    monkeypatch.setattr(gadi, "_execute", fail)
    monkeypatch.setattr(gadi, "_publish", lambda *_: None)
    with pytest.raises(ValueError, match="stale archive"):
        gadi._worker(work, plan, "pc1", 32)
    assert (work / "failures" / "a.json").exists()
    assert not (work / "results" / "a.json").exists()
    with pytest.raises(RuntimeError, match="failures"):
        gadi._dispatch(work, plan, 2, "script")
    assert not list((work / "results").iterdir())


def test_graceful_renewal(monkeypatch, campaign):
    """Allow cleanly stopped workers to be replaced."""
    work, plan = campaign

    def pause(*args):
        raise TimeoutError("dose boundary")

    monkeypatch.setattr(gadi, "_execute", pause)
    monkeypatch.setattr(gadi, "_publish", lambda *_: None)
    monkeypatch.setenv("PC_VALIDATION_STOP", "0")
    gadi._worker(work, plan, "pc1", 32)
    assert (work / "receipts" / "pc1.json").is_file()
    assert not list((work / "failures").iterdir())
    assert not list((work / "results").iterdir())


def test_no_progress(monkeypatch, campaign):
    """A synthetic timeout without a new checkpoint cannot drain the allocation."""
    work, plan = campaign

    def pause(*args):
        monkeypatch.setenv("PC_VALIDATION_STOP", "1")
        raise TimeoutError("no progress")

    monkeypatch.setattr(gadi, "_execute", pause)
    monkeypatch.setattr(gadi, "_publish", lambda *_: None)
    monkeypatch.setenv("PC_VALIDATION_STOP", "101")
    ticks = iter([99, 99, 102])
    monkeypatch.setattr(gadi.time, "time", lambda: next(ticks, 102))
    with pytest.raises(TimeoutError, match="no progress"):
        gadi._worker(work, plan, "pc1", 32)
    assert (work / "failures" / "a.json").is_file()


def test_replacement_after_checkpoint(monkeypatch, campaign):
    """Only replace an ended worker after recording durable progress."""
    work, plan = campaign
    stamp = work / "synthetic_references" / "a" / "falling" / "test" / "checkpoint.npz"

    def pause(*args):
        stamp.parent.mkdir(parents=True)
        stamp.write_bytes(b"checkpoint")
        raise TimeoutError("dose boundary")

    monkeypatch.setattr(gadi, "_execute", pause)
    monkeypatch.setattr(gadi, "_publish", lambda *_: None)
    monkeypatch.setenv("PC_VALIDATION_STOP", "101")
    ticks = iter([99, 99, 102])
    monkeypatch.setattr(gadi.time, "time", lambda: next(ticks, 102))
    gadi._worker(work, plan, "pc1", 32)
    assert (work / "receipts" / "pc1.json").is_file()
    assert not list((work / "failures").iterdir())
