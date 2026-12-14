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
    assert calls == ["qsub", "qselect", "qselect"]


@pytest.mark.parametrize("timeout", [True, False])
def test_qsub_lost_id_can_reattach(monkeypatch, campaign, timeout):
    """Recover the freshly submitted job without issuing a second qsub."""
    work, plan = campaign
    calls = []

    def fake(argv, **kwargs):
        calls.append(argv[0])
        if argv[0] == "qselect":
            return subprocess.CompletedProcess(argv, 0, "369.gadi-pbs", "")
        if timeout:
            raise subprocess.TimeoutExpired(argv, 60)
        return subprocess.CompletedProcess(argv, 0, "Job submitted", "")

    monkeypatch.setattr(gadi, "_pbs", fake)
    assert gadi._dispatch(work, plan, 1, "script") == 1
    assert calls == ["qsub", "qselect"]
    record = json.loads((work / "jobs.json").read_text())["attempts"][0]
    assert record["job_id"] == "369.gadi-pbs"


def test_record_both_submission_streams(monkeypatch, campaign):
    """A rejected submission should retain site diagnostics."""
    work, plan = campaign

    def fake(argv, **kwargs):
        assert argv[0] == "qsub"
        return subprocess.CompletedProcess(argv, 1, "site message", "request denied")

    monkeypatch.setattr(gadi, "_pbs", fake)
    with pytest.raises(RuntimeError, match=r"site message.*request denied"):
        gadi._dispatch(work, plan, 8, "script")
    assert len(json.loads((work / "jobs.json").read_text())["attempts"]) == 1


def _pending(work):
    name = "pv82cf2f31465c"
    record = {"name": name, "log": str(work / "logs" / f"{name}.log")}
    gadi._save(work / "jobs.json", {"attempts": [record]})
    return record


def test_retry_missing_reply(monkeypatch, campaign):
    """Resolve the e21 interruption only on explicit retry after two clean probes."""
    work, plan = campaign
    old = _pending(work)
    done = work / "results" / "a.json"
    done.write_text("completed")
    calls = []

    def fake(argv, **kwargs):
        calls.append(argv[0])
        if argv[0] == "qselect":
            assert argv[argv.index("-N") + 1] == old["name"]
            assert argv[argv.index("-u") + 1] == "sz4640"
            return subprocess.CompletedProcess(argv, 0, "", "")
        assert kwargs["env"]["PC_VALIDATION_WORK"] == str(work)
        return subprocess.CompletedProcess(
            argv, 0, f"Queue notice\n{len(calls)}.gadi-pbs\n", ""
        )

    monkeypatch.setenv("USER", "sz4640")
    monkeypatch.setattr(gadi, "_pbs", fake)
    monkeypatch.setattr(gadi.time, "sleep", lambda _: None)
    assert gadi._dispatch(work, plan, 8, "script", retry=True) == 2
    assert calls == ["qselect", "qselect", "qsub", "qsub"]
    jobs = json.loads((work / "jobs.json").read_text())["attempts"]
    assert jobs[0]["name"] == old["name"]
    assert jobs[0]["ended"]
    assert [j["job_id"] for j in jobs[1:]] == ["3.gadi-pbs", "4.gadi-pbs"]
    assert done.read_text() == "completed"
    monkeypatch.setattr(gadi, "_live", lambda _: True)
    assert gadi._dispatch(work, plan, 8, "script") == 2
    assert calls.count("qsub") == 2


@pytest.mark.parametrize(
    ("rc", "out", "err"),
    [
        (1, "", "server unavailable"),
        (0, "", "server warning"),
        (0, "100.pbs\n200.pbs", ""),
        (0, "unexpected", ""),
    ],
)
def test_retry_does_not_guess(monkeypatch, campaign, rc, out, err):
    """Failed, ambiguous or malformed qselect does not allow another qsub."""
    work, plan = campaign
    old = _pending(work)
    calls = []

    def fake(argv, **kwargs):
        calls.append(argv[0])
        return subprocess.CompletedProcess(argv, rc, out, err)

    monkeypatch.setattr(gadi, "_pbs", fake)
    with pytest.raises(RuntimeError, match="qselect") as info:
        gadi._dispatch(work, plan, 8, "script", retry=True)
    assert (err or out.splitlines()[0]) in str(info.value)
    assert calls == ["qselect"]
    assert json.loads((work / "jobs.json").read_text())["attempts"] == [old]


def test_reappearing_job(monkeypatch, campaign):
    """An accepted job can become visible on the second query."""
    work, plan = campaign
    _pending(work)
    replies = iter(["", "1099.gadi-pbs"])

    def fake(argv, **kwargs):
        assert argv[0] == "qselect"
        return subprocess.CompletedProcess(argv, 0, next(replies), "")

    monkeypatch.setattr(gadi, "_pbs", fake)
    monkeypatch.setattr(gadi.time, "sleep", lambda _: None)
    monkeypatch.setattr(gadi, "_live", lambda job: job == "1099.gadi-pbs")
    assert gadi._dispatch(work, plan, 1, "script", retry=True) == 1
    assert (
        json.loads((work / "jobs.json").read_text())["attempts"][0]["job_id"]
        == "1099.gadi-pbs"
    )


def test_existing_campaign_script(monkeypatch, tmp_path):
    """An updated launcher reuses the previous directory and pinned PBS script."""
    repo = tmp_path / "checkout"
    repo.mkdir()
    runs = tmp_path / "runs"
    old = "e" * 40
    work = runs / gadi.FAMILY / old
    monkeypatch.setattr(gadi.data, "design", lambda _: {"parent": "runtime"})
    plan = gadi._design(runs, old)
    gadi._init(work, plan)
    monkeypatch.setattr(gadi, "_runs", lambda: runs)
    commands = []

    def git(*args):
        commands.append(args)
        return {"branch": gadi.BRANCH, "rev-parse": "b" * 40, "show": "script"}.get(
            args[0], ""
        )

    def dispatch(dest, manifest, lanes, script, *, retry):
        assert retry
        assert dest == work
        assert manifest == plan
        assert script == "script\n"
        return 0

    monkeypatch.setattr(gadi, "_git", git)
    monkeypatch.setattr(gadi, "_dispatch", dispatch)
    monkeypatch.setattr(gadi.sys, "argv", ["driver", "retry", "--work", str(work)])
    gadi.main()
    assert ("show", f"{old}:{gadi.SCRIPT}") in commands
    assert ("merge-base", "--is-ancestor", old, "b" * 40) in commands
    monkeypatch.setattr(gadi.sys, "argv", ["driver", "retry", "--work", str(repo)])
    with pytest.raises(ValueError, match="campaign"):
        gadi.main()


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
