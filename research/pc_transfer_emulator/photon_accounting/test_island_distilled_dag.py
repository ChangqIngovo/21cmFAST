"""The login-side planner submits PBS dependencies without running analysis."""

import json
from pathlib import Path

import pytest

from . import island_distilled_gadi as g


def _config(root: Path, full=True):
    return {
        "revision": "revision",
        "study": str(root / "study"),
        "work": str(root / g.PARENT),
        "previous": str(root / g.REFERENCE),
        "fine": str(root / "fine"),
        "coarse": str(root / "coarse"),
        "runtime": str(root / "runtime"),
        "trained": str(root / "train"),
        "multi_epoch": full,
        "spatial": True,
    }


@pytest.mark.parametrize("full", [False, True])
def test_cold_start_uses_only_pbs_for_validation(tmp_path, monkeypatch, full):
    """Submit full and late-only field groups behind both upstream dependencies."""
    cfg = _config(tmp_path, full)
    output = tmp_path / "output"
    calls = {}

    def queue(repo, revision, owner, task, script, env, deps, **opts):
        assert owner == output
        assert script == g.WORKER
        assert env["PC_DISTILLED_TASK"] == task
        calls[task] = (deps, opts)
        return f"{task}.pbs"

    monkeypatch.setattr(g.campaign, "_launch", queue)
    for obj, fn in (
        (g, "_models"),
        (g, "report"),
        (g.spatial, "adopt"),
        (g, "inputs_for"),
    ):
        monkeypatch.setattr(
            obj, fn, lambda *a, **kw: pytest.fail("Login-node computation")
        )

    job = g.schedule_after_training(output, cfg, ["11.pbs"], ["12.pbs", "11.pbs"])
    assert job == "report.pbs"
    assert calls["adopt"][0] == ["11.pbs", "12.pbs"]
    fields = {g.case_id(c) for c in g.cases(full)}
    assert len(fields) == (206 if full else 8)
    joins = {name for name in calls if name.startswith("report_join_")}
    assert fields == set(calls) - {"adopt", "report"} - joins
    assert all(
        calls[t] == (["adopt.pbs"], {"check_dependencies": True}) for t in fields
    )
    report_parents = set(calls["report"][0])
    for join in joins:
        report_parents.remove(f"{join}.pbs")
        report_parents.update(calls[join][0])
    assert report_parents == {"adopt.pbs", *(f"{t}.pbs" for t in fields)}
    for task in ("adopt", "report"):
        assert "ncpus=1," in calls[task][1]["resources"]
    assert g.data.read_result(output / "campaign.json") == cfg


def test_worker_adopts_bound_models_and_scheduler_reuses_published_cases(
    tmp_path, monkeypatch
):
    """Verify adoption, resume from score receipts, and authenticate the completed report."""
    cfg = _config(tmp_path, False)
    output = tmp_path / "out"
    output.mkdir()
    g._save(output / "campaign.json", g.data.signed(cfg))
    study, previous = Path(cfg["study"]), Path(cfg["previous"])
    study.mkdir()
    previous.mkdir()
    (study / "campaign.json").write_text(json.dumps({"parent": cfg["runtime"]}))
    upstream = {k: cfg[k] for k in ("study", "work", "fine", "coarse")}
    upstream["revision"] = g.REFERENCE
    (previous / "campaign.json").write_text(json.dumps(upstream))
    ident = {"trajectory": "t", "distilled": "d", "front": "f"}

    def fake_adopt(dest, trained, *, revision):
        assert dest == output
        assert trained == Path(cfg["trained"])
        assert revision == cfg["revision"]
        for name in ("trajectory.json", "emulator.json"):
            (dest / name).touch()

    monkeypatch.setattr(g.spatial, "adopt", fake_adopt)
    monkeypatch.setattr(g, "_models", lambda *args: (None, None, ident))
    g._worker(output, "adopt", 1)
    assert g._adopted_identity(output, cfg) == ident
    with pytest.raises(ValueError, match="different validation"):
        g._adopted_identity(output, {**cfg, "trained": "changed"})

    monkeypatch.setattr(
        g, "_models", lambda *args: pytest.fail("reopened models for report")
    )

    def fake_report(dest, saved, *, write):
        assert dest == output
        assert saved == ident
        assert not write
        return {"complete": False}

    monkeypatch.setattr(g, "report", fake_report)
    with pytest.raises(RuntimeError, match="missing validation cases"):
        g._worker(output, "report", 1)
    case_list = list(g.cases(False))
    (output / "scores").mkdir()
    for c in case_list:
        (output / "scores" / (g.case_id(c) + ".json")).touch()
    calls = []

    def queue(repo, rev, owner, task, script, env, deps, **opts):
        calls.append((task, deps))
        return task

    monkeypatch.setattr(g.campaign, "_launch", queue)
    assert g.schedule_after_training(output, cfg, [], []) == "report"
    assert calls == [("report", [])]
    result = {
        "complete": True,
        "output": str(output),
        "model_identity": ident,
        "expected": 8,
        "completed": 8,
        "missing": [],
    }
    g._save(output / "summary.json", g.data.signed(result))
    assert g.schedule_after_training(output, cfg, [], []) is None
    assert calls == [("report", [])]
    missing = g.case_id(case_list[0])
    (output / "scores" / (missing + ".json")).unlink()
    calls.clear()
    assert g.schedule_after_training(output, cfg, [], []) == "report"
    assert calls == [(missing, []), ("report", [missing])]
    doc = json.loads((output / "summary.json").read_text())
    doc["completed"] = 7
    (output / "summary.json").write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="Changed"):
        g.schedule_after_training(output, cfg, [], [])


def test_adopt_rejects_other_reference_geometry(tmp_path):
    """Reject diverging path-reference archives before copying the standalone model."""
    cfg = _config(tmp_path)
    previous = Path(cfg["previous"])
    previous.mkdir()
    upstream = {k: cfg[k] for k in ("study", "work", "fine", "coarse")}
    upstream.update(revision=g.REFERENCE, coarse=cfg["fine"])
    (previous / "campaign.json").write_text(json.dumps(upstream))
    with pytest.raises(ValueError, match="Pinned reference campaign"):
        g._adopt_validation_models(tmp_path, cfg)


def test_history_scores_wait_only_for_local_labels_and_reuse_older_groups(
    tmp_path, monkeypatch
):
    """When a legacy group stops, only its missing individual fields are resubmitted."""
    cfg, output = _config(tmp_path), tmp_path / "out"
    output.mkdir()
    history = [c for c in g.cases(True) if c[0] == "history"]
    first = history[0]
    same_group = [c for c in history if g.task_id(c) == g.task_id(first)]
    second = next(c for c in history if g.task_id(c) != g.task_id(first))
    selected = [*same_group, second]
    monkeypatch.setattr(g, "cases", lambda full: iter(selected))
    (output / "scores").mkdir()
    done = same_group[1]
    (output / "scores" / (g.case_id(done) + ".json")).touch()
    path = output / "successor_jobs.json"
    records = {g.task_id(first): [{"job_id": "33.pbs", "name": "legacy"}]}
    g._save(path, records)
    live = ["33.pbs"]
    monkeypatch.setattr(
        g.campaign, "current_job", lambda attempt: live[0] if live else None
    )
    calls = {}

    def queue(repo, revision, owner, name, script, env, deps, **opts):
        calls[name] = deps
        return f"{name}.pbs"

    monkeypatch.setattr(g.campaign, "_launch", queue)
    refs = {c: [f"{i + 10}.pbs"] for i, c in enumerate(selected)}
    parents = ":".join(refs[c][0] for c in same_group)

    def state(job, *, history=False):
        if job == "33.pbs":
            return {"job_state": "H", "depend": "afterok:" + parents}
        return {"job_state": "Q"}

    monkeypatch.setattr(g.campaign, "_pbs_attributes", state)
    for stage in ("running", "replaced", "ended"):
        if stage == "replaced":
            refs = {**refs, first: ["123.pbs"]}
        calls.clear()
        report = g.schedule_after_training(
            output, cfg, ["train.pbs"], ["front.pbs"], field_jobs=refs
        )
        assert report == "report.pbs"
        assert calls["adopt"] == ["train.pbs", "front.pbs"]
        assert calls[g.case_id(second)] == ["adopt.pbs", *refs[second]]
        if stage == "running":
            assert set(calls) == {"adopt", "report", g.case_id(second)}
            assert set(calls["report"]) == {
                "33.pbs",
                "adopt.pbs",
                g.case_id(second) + ".pbs",
            }
        else:
            for c in selected:
                if c != done:
                    assert calls[g.case_id(c)] == ["adopt.pbs", *refs[c]]
            assert g.case_id(done) not in calls
            assert "33.pbs" not in calls["report"]
        if stage == "replaced":
            live.clear()


def test_single_history_worker_scores_one_epoch(tmp_path, monkeypatch):
    """A single field and a legacy group share receipts while preserving case isolation."""
    cfg, output = _config(tmp_path), tmp_path / "out"
    output.mkdir()
    g._save(output / "campaign.json", g.data.signed(cfg))
    case = next(c for c in g.cases(True) if c[0] == "history")
    grouped = [c for c in g.cases(True) if g.task_id(c) == g.task_id(case)]
    monkeypatch.setattr(g, "_models", lambda *args: (None, None, {"models": "test"}))
    monkeypatch.setattr(g.spatial, "MODELS", {})
    seen = []
    monkeypatch.setattr(g, "inputs_for", lambda c, *args: c)

    def score(c, predictors, inputs):
        assert c == inputs
        seen.append(c)
        return {"case": list(c)}

    monkeypatch.setattr(g, "score_case", score)
    g._worker(output, g.case_id(case), 1)
    assert seen == [case]
    g._worker(output, g.task_id(case), 1)
    assert seen == grouped
    g._worker(output, g.case_id(case), 1)
    assert seen == grouped


def test_final_report_reattaches_only_to_a_covering_pbs_dependency(
    tmp_path, monkeypatch
):
    """Keep an existing report for unchanged jobs and replace stale dependency edges."""
    from types import SimpleNamespace

    calls = []

    def submit(cmd, **opts):
        if cmd[0] == "qstat":
            return SimpleNamespace(
                returncode=0, stdout="    job_state = Q\n", stderr=""
            )
        calls.append(cmd)
        return SimpleNamespace(
            returncode=0, stdout=f"{100 + len(calls)}.gadi", stderr=""
        )

    monkeypatch.setattr(g.campaign, "_pbs", submit)
    monkeypatch.setattr(
        g.campaign.subprocess, "check_output", lambda *args, **kw: "pbs"
    )
    monkeypatch.setattr(g.campaign, "current_job", lambda row: row["job_id"])
    path = tmp_path / "successor_jobs.json"
    g._save(path, {"report": [{"name": "legacy", "job_id": "50.gadi"}]})

    def reserve(deps):
        return g.campaign._launch(
            tmp_path,
            "rev",
            tmp_path,
            "report",
            "pbs",
            {},
            deps,
            check_dependencies=True,
        )

    assert reserve(["2.gadi", "1.gadi"]) == "101.gadi"
    assert reserve(["1.gadi"]) == "101.gadi"
    assert reserve(["3.gadi", "1.gadi"]) == "102.gadi"
    assert reserve(["1.gadi", "3.gadi"]) == "102.gadi"
    assert len(calls) == 2
    assert "depend=afterok:1.gadi:3.gadi" in calls[-1]
    assert all("-f" in cmd for cmd in calls)


def test_legacy_afterok_edges_and_released_dependencies(monkeypatch):
    """Recover matching held jobs, and distinguish successful parents from replacements."""
    from types import SimpleNamespace

    parent = {"job_state": "F", "Exit_status": "0"}

    def qstat(cmd):
        if cmd == ["qstat", "-f", "72.gadi"]:
            raw = "    job_state = H\n    depend = afterany:2.gadi,afterok:1.gadi@host:\n\t3.gadi\n    Priority = 0"
        else:
            assert cmd in (["qstat", "-xf", "2.gadi"], ["qstat", "-xf", "4.gadi"])
            raw = "\n".join(f"    {k} = {v}" for k, v in parent.items())
        return SimpleNamespace(returncode=0, stdout=raw, stderr="")

    monkeypatch.setattr(g.campaign, "_pbs", qstat)
    cover = g.campaign._covers_dependencies
    assert cover("72.gadi", {}, ["1.gadi", "3.gadi", "4.gadi"])
    parent.update(job_state="Q")
    assert not cover("72.gadi", {}, ["2.gadi"])
    parent.update(job_state="F", Exit_status="1")
    assert not cover("72.gadi", {}, ["4.gadi"])
    monkeypatch.setattr(
        g.campaign,
        "_pbs",
        lambda cmd: SimpleNamespace(returncode=1, stdout="", stderr="server down"),
    )
    with pytest.raises(RuntimeError, match="server down"):
        cover("72.gadi", {}, ["4.gadi"])
