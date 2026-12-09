"""Regression checks for Gadi reference reuse, finite targets, and PBS dependencies."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from . import island_successor_gadi as gadi
from . import island_successor_gadi_score as score
from . import island_teacher_path_audit as path


def test_registered_fields_upgrade_without_replacing_native_scores(tmp_path):
    """Native-only evidence cannot satisfy an anchor or overwrite future angular labels."""
    work, study = tmp_path / "c2", tmp_path / "study"
    seed = gadi.data.HISTORY_SEEDS[0]
    arm = "rising"
    z = next(z for z in gadi.data.EPOCHS if z not in gadi.data.ANCHORS)
    case = ("history", seed, arm, z)
    assert len(list(gadi._cases())) == 201
    assert gadi._kind(study, work, case) is None
    for sc in ("fid_flat", "fid_rising"):
        native = work / "original" / str(seed) / sc
        native.mkdir(parents=True)
        (native / "ready.json").touch()
    assert gadi._kind(study, work, case) == "8L-native"
    assert gadi._kind(study, work, ("history", seed, arm, 20.0)) is None
    for order in (384, 1536):
        raw = work / gadi.data.reference_case(seed, z, arm, order)
        raw.mkdir()
        (raw / "result.json").touch()
        assert gadi._kind(study, work, case) == ("8L" if order == 1536 else None)


def test_signed_coarse_reference_is_bound_to_same_native_and_length(tmp_path):
    """A converged 12L coarse field cannot be accepted as a different period or order."""
    c = np.ones((3,) * 3)
    s = c * 0.25
    ions = s.copy()
    ident = path._identity("historical", "rising", s, c, 12, 384)
    dest = path.case_dir(tmp_path, "historical", "rising", 12, 384)
    dest.mkdir(parents=True)
    state = {
        "identity": ident,
        "completed": 32,
        "escaped": 0.0,
        "pending": 0.0,
        "ions_sha256": path.teacher._digest(ions),
    }
    np.savez(
        dest / "checkpoint.npz", state=json.dumps(path.receipt.signed(state)), ions=ions
    )
    x, lg, _ = score._read_ref(tmp_path, "rising", 12, 384, s, c)
    assert np.all(x == 0.75)
    assert lg == {"escaped": 0.0, "pending": 0.0}
    with pytest.raises(ValueError, match="Invalid signed"):
        score._read_ref(tmp_path, "rising", 12, 384, s * 2, c)
    with pytest.raises(ValueError, match="Unregistered"):
        path.case_dir(tmp_path, "historical", "rising", 8, 384)
    assert path.case_dir(tmp_path, "historical", "rising", 12, 1536).name == "path12"


def test_dispatch_reuses_fine_and_waits_for_missing_same_path_controls(
    tmp_path, monkeypatch
):
    """Four missing 384 cases and one training fit feed four long scores and one summary."""
    study, work, out, fine, coarse = [
        tmp_path / k for k in ("study", "work", "out", "fine", "coarse")
    ]
    study.mkdir()
    (study / "campaign.json").write_text(json.dumps({"parent": str(tmp_path)}))
    fine.mkdir()
    monkeypatch.setattr(gadi.teachers, "submit", lambda *args: None)
    monkeypatch.setattr(gadi.teachers, "_ready", lambda s, w, arm, p, d=1536: d == 1536)
    monkeypatch.setattr(gadi, "_kind", lambda *args: None)
    jobs = {}

    def queue(repo, revision, owner, name, worker, env, deps=()):
        jobs[name] = (owner, env, list(deps))
        return name + ".gadi"

    monkeypatch.setattr(gadi, "_launch", queue)
    gadi._queue(study, work, out, fine, "prior", coarse, "succ", {"bundle_sha256": "s"})
    assert len(jobs) == 10
    assert "fit.gadi" in jobs["path_rising_12"][2]
    assert "rising_12_d384.gadi" in jobs["path_rising_12"][2]
    assert len(jobs["report"][2]) == 4
    assert jobs["rising_12_d384"][0] == coarse
    assert jobs["rising_12_d384"][1]["PC_PATH_ACTION"] == "single"
    assert not any(k.startswith("history") for k in jobs)


def test_pbs_reattaches_instead_of_duplicating(tmp_path, monkeypatch):
    """Dependencies are captured once and rediscovery reuses the live job."""
    calls = []
    monkeypatch.setattr(
        gadi,
        "_pbs",
        lambda cmd, **kw: (
            calls.append(cmd)
            or SimpleNamespace(returncode=0, stdout="123.gadi", stderr="")
        ),
    )
    monkeypatch.setattr(
        gadi.subprocess, "check_output", lambda *args, **kw: "pinned script"
    )
    monkeypatch.setattr(gadi, "current_job", lambda a: a["job_id"])
    for _ in range(2):
        assert (
            gadi._launch(
                tmp_path,
                "rev",
                tmp_path,
                "job",
                "worker",
                {"K": "v"},
                [None, "42.gadi", "42.gadi"],
            )
            == "123.gadi"
        )
    assert len(calls) == 1
    assert "depend=afterok:42.gadi" in calls[0]


def test_long_score_with_matched_controls_and_focal_coordinates(tmp_path, monkeypatch):
    """Exercise the production scorer and independent photon ledger on small fixture inputs."""
    from . import island_front_path_model as front
    from . import island_path_forecast as serving

    c = np.ones((8,) * 3)
    s = (np.arange(c.size).reshape(c.shape) + 1) / (c.size * 4)
    c2 = {"bundle_sha256": "bundle", "model_sha256": "c2"}
    model = {"model_sha256": "front", "front_calibration_sha256": "cal"}
    monkeypatch.setattr(serving, "load_bundle", lambda *a, **kw: c2)
    monkeypatch.setattr(front, "attach", lambda *a, **kw: model)
    calls = []

    def forecast(bundle, src, cap, **kwargs):
        calls.append((bundle["model_sha256"], kwargs["periods"]))
        return 1 - src / cap, {"predicted_unabsorbed": 0.0}

    monkeypatch.setattr(serving, "forecast", forecast)
    monkeypatch.setattr(path, "_inputs", lambda *a, **kw: (s, c, None))
    monkeypatch.setattr(gadi.data, "inputs", lambda *a: ({"s": s, "c": c}, None, None))
    monkeypatch.setattr(
        score, "_focus", lambda *a: {"island": [[1, 2, 3]], "shell": [[1, 2, 4]]}
    )
    raw = tmp_path / "teachers"
    for arm in gadi.data.ARMS:
        for order in (384, 1536):
            dest = path.case_dir(raw, "historical", arm, 12, order)
            dest.mkdir(parents=True)
            ident = path._identity("historical", arm, s, c, 12, order)
            state = {
                "identity": ident,
                "completed": 32,
                "escaped": 0.0,
                "pending": 0.0,
                "ions_sha256": path.teacher._digest(s),
            }
            np.savez(
                dest / "checkpoint.npz",
                state=json.dumps(path.receipt.signed(state)),
                ions=s,
            )
    out = tmp_path / "scores"
    for arm in gadi.data.ARMS:
        result = score.long_case(tmp_path, tmp_path, out, raw, raw, arm, 12, 1)
        assert result["methods"]["path_front"]["score"]["scientific_pass"]
        assert result["methods"]["path_front"]["response"]["pass"]
        focal = result["focal_regions"]["island"][0]
        assert focal["ijk"] == [1, 2, 3]
        assert focal["path_front_abs_delta"] == 0
    assert set(calls) == {("front", 12), ("c2", 12), ("c2", 8)}
    pair = {arm: gadi._long_receipt(out, arm, 12, c2, "cal") for arm in gadi.data.ARMS}
    assert score.contrasts(pair)["path_front"]["pass"]


def test_report_without_teachers_retains_each_missing_case(tmp_path):
    """An empty production archive cannot turn partial native coverage into a full pass."""
    model = {"bundle_sha256": "parent"}
    report = gadi.report(
        tmp_path / "study", tmp_path / "work", tmp_path, model, write=True
    )
    assert report["counts"]["reference_8L"] == 0
    assert len(report["pending_original_inputs"]) == 201
    assert not report["all_measured_requirements_pass"]
    assert (
        report["history_steps"][str(gadi.data.HISTORY_SEEDS[0])]["front"]["expected"]
        == 94
    )
    assert not gadi.data.read_result(tmp_path / "summary.json")[
        "full_reference_coverage"
    ]


def test_watch_pbs_states_and_missing_receipt(tmp_path, monkeypatch):
    """One batched qstat identifies live work and reports a stopped allocation with its log."""
    manifest = tmp_path / "jobs.json"
    manifest.write_text(
        json.dumps(
            {
                "fit": [{"name": "job", "job_id": "1.gadi", "log": "/logs/fit"}],
                "case": [{"name": "case", "job_id": "2.gadi", "log": "/logs/case"}],
            }
        )
    )
    checks = []

    def qstat(cmd):
        checks.append(cmd)
        return SimpleNamespace(
            stdout="Job Id: 1.gadi\n   job_state = R\nJob Id: 2.gadi\n   job_state = F\n",
            returncode=0,
        )

    monkeypatch.setattr(gadi, "_pbs", qstat)
    monkeypatch.setattr(gadi, "current_job", lambda attempt: None)
    tasks = [(manifest, "fit"), (manifest, "case")]
    assert gadi._terminal(tasks[:1]) is None
    key, msg = gadi._terminal(tasks)
    assert key == tasks[1]
    assert "2.gadi" in msg
    assert "/logs/case" in msg
    assert checks[-1] == ["qstat", "-f", "1.gadi", "2.gadi"]


def test_watch_concludes_on_scientific_failure_and_stops_on_worker_failure(
    tmp_path, monkeypatch
):
    """Scientific failure completes with a signed report; missing results after qdel are operational failures."""
    parent = {"bundle_sha256": "b"}
    (tmp_path / "campaign.json").write_text(
        json.dumps(
            {
                "study": str(tmp_path),
                "work": str(tmp_path),
                "fine": str(tmp_path / "p"),
                "coarse": str(tmp_path / "c"),
                "parent": "b",
            }
        )
    )
    task = (tmp_path / "jobs.json", "s")
    monkeypatch.setattr(gadi, "_unfinished", lambda *args: [task])
    monkeypatch.setattr(
        gadi, "_terminal", lambda missing: (task, "Stopped task s; log example.log")
    )
    with pytest.raises(SystemExit, match=r"example.log"):
        gadi.watch(tmp_path, tmp_path, tmp_path, parent)
    monkeypatch.setattr(gadi, "_unfinished", lambda *args: [])

    def measured(*args, **kw):
        result = {
            "failed_front_gates": [{"case": "test", "gates": ["power"]}],
            "pending_original_inputs": [],
            "native_only_without_reference": [],
        }
        (tmp_path / "summary.json").write_text(json.dumps(gadi.data.signed(result)))
        return result

    monkeypatch.setattr(gadi, "report", measured)
    assert gadi.watch(tmp_path, tmp_path, tmp_path, parent) is None
