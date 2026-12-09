"""Recover a missing campaign through actual scheduler launch paths and mock PBS receipts."""

import json
from types import SimpleNamespace

import pytest

from . import island_pbs_recovery as recovery
from . import island_study_gadi as original
from . import island_successor_gadi as campaign


def _campaign(tmp_path, monkeypatch, *, outcome):
    initial, scores = tmp_path / "original", tmp_path / "scores"
    originals = [f"seed{seed}_z6.5_rising_path8_d384" for seed in range(3)]
    fields = [f"history_123_rising_z{i}_p8" for i in range(40)]
    initial.mkdir()
    stages, ids, waves = {}, {}, []
    monkeypatch.setattr(
        original, "_complete", lambda folder, task: (folder / task).is_file()
    )
    monkeypatch.setattr(original, "completed_doses", lambda *a: 0)
    monkeypatch.setattr(original.subprocess, "check_output", lambda *a, **kw: "worker")

    def scheduler(cmd, **opts):
        assert cmd[0] == "qsub"
        assert not any("depend=" in x for x in cmd)
        env = opts["env"]
        case = env.get("PC_ISLAND_TASK") or env["CASE"]
        owner = initial if "PC_ISLAND_TASK" in env else scores
        key = owner / case
        assert key not in stages
        if owner == scores:
            assert (initial / "report").is_file()
        if key == scores / "report":
            assert all((scores / name).is_file() for name in fields)
        job = f"{len(stages) + 1}.gadi-pbs"
        ids[job] = key
        stages[key] = job
        return SimpleNamespace(returncode=0, stdout=job, stderr="")

    monkeypatch.setattr(campaign, "_pbs", scheduler)
    monkeypatch.setattr(original, "_pbs", scheduler)

    def states(jobs):
        wave = [ids[j] for j in jobs]
        waves.append(wave)
        states = {}
        for job, key in zip(jobs, wave, strict=True):
            if outcome == "success" or key != initial / originals[0]:
                key.touch()
                status = {"job_state": "F", "Exit_status": 0}
            elif outcome == "expired":
                status = None
            else:
                status = {"job_state": "F", "Exit_status": outcome}
            states[job] = status
        return states

    monkeypatch.setattr(recovery, "_states", states)

    def submit(args):
        roots = original._dispatch(
            tmp_path, initial, {"cases": originals, "parent": "runtime"}
        )
        ref = roots.get("report")
        remaining = []
        for name in fields:
            if not (scores / name).is_file():
                job = campaign._launch(
                    tmp_path, "rev", scores, name, "score.pbs", {"CASE": name}, [ref]
                )
                remaining.append(job)
        result = scores / "report"
        if result.exists():
            return None, result
        return campaign._launch(
            tmp_path,
            "rev",
            scores,
            "report",
            "score.pbs",
            {"CASE": "report"},
            remaining,
        ), result

    return submit, stages, waves


def test_real_submission_paths_recover_parallel_waves(tmp_path, monkeypatch):
    """Submit independent producers and scores with no submitted dependency edges."""
    submit, stages, waves = _campaign(tmp_path, monkeypatch, outcome="success")
    result = recovery.recover(None, tmp_path / "output", planner=submit)
    assert result == (None, tmp_path / "scores" / "report")
    assert [len(wave) for wave in waves] == [1, 2, 1, 1, 32, 7, 1]
    assert len(stages) == 45
    recovery.recover(None, tmp_path / "output", planner=submit)
    assert len(stages) == 45


@pytest.mark.parametrize("outcome", [0, 1, "expired"])
def test_missing_canary_receipt_stops_and_stays_stopped(tmp_path, monkeypatch, outcome):
    """A lost, failed or falsely successful worker cannot release siblings on resume."""
    submit, stages, waves = _campaign(tmp_path, monkeypatch, outcome=outcome)
    for _ in range(2):
        with pytest.raises(
            RuntimeError, match=r"no required output after PBS 1.gadi-pbs.*Inspect"
        ):
            recovery.recover(None, tmp_path / "out", planner=submit)
    assert len(stages) == 1
    assert len(waves) == 1
    saved = json.loads((tmp_path / "out" / "recovery_state.json").read_text())
    assert saved["phase"] == "stopped"


def test_qstat_history_batch_requires_all_ids(monkeypatch):
    """Distinguish expired history from a truncated or failed PBS status query."""
    payload = SimpleNamespace(
        returncode=0,
        stdout=json.dumps({"Jobs": {"1.gadi-pbs": {"job_state": "Q"}}}),
        stderr="",
    )
    monkeypatch.setattr(recovery, "_pbs", lambda cmd: payload)
    with pytest.raises(RuntimeError, match="Incomplete qstat"):
        recovery._states(["1.gadi-pbs", "2.gadi-pbs"])
    payload.stderr = "qstat: Unknown Job Id 2.gadi-pbs"
    payload.returncode = 153
    assert recovery._states(["1.gadi-pbs", "2.gadi-pbs"]) == {
        "1.gadi-pbs": {"job_state": "Q"},
        "2.gadi-pbs": None,
    }
    payload.stderr = "server unavailable"
    with pytest.raises(RuntimeError, match="server unavailable"):
        recovery._states(["1.gadi-pbs"])


@pytest.mark.parametrize("accepted", [False, True])
def test_restore_canary_with_missing_qsub_reply(tmp_path, monkeypatch, accepted):
    """Look up the pre-submission name after disconnect without repeating a canary."""
    submit, issued, _ = _campaign(tmp_path, monkeypatch, outcome="success")
    real = original._pbs
    first_name = None

    def lose_reply(cmd, **options):
        nonlocal first_name
        first_name = cmd[cmd.index("-N") + 1]
        if accepted:
            real(cmd, **options)
        return SimpleNamespace(returncode=1, stdout="", stderr="disconnected")

    monkeypatch.setattr(original, "_pbs", lose_reply)
    with pytest.raises(RuntimeError, match="disconnected"):
        recovery.recover(None, tmp_path / "out", planner=submit)
    assert first_name

    def find_attempt(attempt):
        assert attempt["name"] == first_name
        if accepted:
            attempt["job_id"] = next(iter(issued.values()))

    monkeypatch.setattr(original, "_pbs", real)
    monkeypatch.setattr(recovery, "_recover", find_attempt)
    if accepted:
        assert recovery.recover(None, tmp_path / "out", planner=submit)[0] is None
        assert len(issued) == 45
    else:
        with pytest.raises(RuntimeError, match="qsub reply missing"):
            recovery.recover(None, tmp_path / "out", planner=submit)
        assert not issued


def test_cold_production_plan_stops_at_independent_canaries(tmp_path, monkeypatch):
    """Exercise all 206 registered cases through the normal production planner."""
    from . import island_distilled_gadi as science
    from . import island_pbs_submit as driver
    from .island_revision_gadi import STUDY_COMMIT

    args = SimpleNamespace(
        action="spatial-submit",
        revision="committed",
        root=tmp_path / "models",
        forecast=[],
        repo=tmp_path / "repo",
        runtime=tmp_path / "runtime",
        angular=tmp_path / "angular",
        study=tmp_path / STUDY_COMMIT,
        work=tmp_path / science.PARENT,
        previous=tmp_path / science.REFERENCE,
        path_root=tmp_path / "paths",
    )
    monkeypatch.setattr(
        original,
        "_design",
        lambda *a: {
            "commit": STUDY_COMMIT,
            "parent": str(args.runtime),
            "angular": str(args.angular),
            "cases": [original.FOCUS_CASE, *original.STUDY_CASES],
        },
    )
    monkeypatch.setattr(original.subprocess, "check_output", lambda *a, **kw: "worker")
    monkeypatch.delenv("PC_SUCCESSOR_FINE_PATH", raising=False)
    monkeypatch.delenv("PC_SPATIAL_REFERENCE_LANES", raising=False)
    launches = []

    def pbs(cmd, **opts):
        env = opts["env"]
        assert cmd[0] == "qsub"
        assert "-W" not in cmd
        launches.append(
            next(
                env[k]
                for k in (
                    "PC_ISLAND_TASK",
                    "PCV3_TASK",
                    "PC_PATH_ACTION",
                    "PC_DISTILLED_TASK",
                )
                if k in env
            )
        )
        return SimpleNamespace(
            returncode=0, stderr="", stdout=f"{len(launches)}.gadi-pbs"
        )

    monkeypatch.setattr(original, "_pbs", pbs)
    monkeypatch.setattr(campaign, "_pbs", pbs)
    output = args.root / args.revision / "spatial"

    def fail_native(jobs):
        return {
            jid: (
                {"job_state": "F", "Exit_status": 2}
                if launches[int(jid.split(".")[0]) - 1].startswith("native_")
                else {"job_state": "Q"}
            )
            for jid in jobs
        }

    monkeypatch.setattr(recovery, "_states", fail_native)
    assert len(list(science.cases())) == 206
    with pytest.raises(RuntimeError, match=r"native_.*exit 2"):
        recovery.recover(args, output, planner=driver.submit)
    assert 3 <= len(launches) < 10
    assert sum(task.startswith("native_") for task in launches) == 1
    assert not any(
        t.startswith(("history_", "historical_", "validation_", "primary_"))
        for t in launches
    )
    assert "report" not in launches
    assert (output / "reference_plan.json").is_file()
