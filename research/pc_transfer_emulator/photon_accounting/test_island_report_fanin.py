"""PBS report fan-in bounds and recovery of in-flight validation submissions."""

import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import pytest

from research.pc_transfer_emulator.gadi_campaign import submit as pbs

from . import island_distilled_gadi as g


def test_bounded_joins_reuse_inflight_subgroups_and_follow_a_retried_score(
    tmp_path, monkeypatch
):
    """A replacement score changes only its own join and the final report."""
    fields = list(g.cases())
    scores = {case: f"{1000 + n}.gadi" for n, case in enumerate(fields)}
    prepare = ["10.gadi"]
    new_jobs = {}
    receipts = tmp_path / "successor_jobs.json"
    monkeypatch.setattr(g.campaign.subprocess, "check_output", lambda *a, **k: "pbs")
    monkeypatch.setattr(g.campaign, "current_job", lambda row: row.get("job_id"))

    def reserve(cmd, **opts):
        key = opts["env"]["PC_DISTILLED_TASK"]
        parents = next(x for x in cmd if x.startswith("depend=afterok:")).split(":")[1:]
        assert len(parents) <= g.REPORT_FANIN
        job_id = f"{3000 + sum(map(len, new_jobs.values()))}.gadi"
        new_jobs.setdefault(key, []).append((job_id, set(parents)))
        return SimpleNamespace(returncode=0, stdout=job_id, stderr="")

    monkeypatch.setattr(g.campaign, "_pbs", reserve)

    def launch(task, deps, *, metadata):
        assert metadata
        return g.campaign._launch(
            tmp_path,
            "rev",
            tmp_path,
            task,
            g.WORKER,
            {"PC_DISTILLED_TASK": task},
            deps,
            check_dependencies=True,
        )

    def schedule():
        return g._report_dependencies(tmp_path, fields, scores, prepare, launch)

    first = schedule()
    joins = [task for task in new_jobs if task.startswith("report_join_")]
    assert len(joins) == 9
    assert new_jobs["report"][-1][1] == {
        *prepare,
        *(new_jobs[name][0][0] for name in joins),
    }
    assert set.union(*(new_jobs[name][0][1] for name in joins)) == set(scores.values())
    assert schedule() == first
    assert all(len(attempts) == 1 for attempts in new_jobs.values())
    # Whole join 0 and most of join 1 have already published their fields.
    for case in fields[: g.REPORT_FANIN * 2 - 1]:
        del scores[case]
    assert schedule() == first
    assert all(len(attempts) == 1 for attempts in new_jobs.values())
    changed = fields[g.REPORT_FANIN * 2]
    former = scores[changed]
    scores[changed] = "5000.gadi"
    assert schedule() != first
    retried = [name for name in joins if len(new_jobs[name]) == 2]
    assert len(retried) == 1
    past, replacement = new_jobs[retried[0]]
    assert former in past[1]
    assert "5000.gadi" in replacement[1]
    assert replacement[0] in new_jobs["report"][-1][1]
    assert past[0] not in new_jobs["report"][-1][1]
    assert len(g.campaign._read(receipts)["report"]) == 2


@pytest.mark.parametrize("recorded", [False, True])
def test_preexisting_flat_report_with_lost_ack_needs_no_join_jobs(
    tmp_path, monkeypatch, recorded
):
    """Recover a prior qsub by name and verify that it already covers the 206 scores."""
    fields = list(g.cases())
    scores = {case: f"{1000 + n}.gadi" for n, case in enumerate(fields)}
    dep = ["10.gadi", *scores.values()]
    attempt = {"name": "existing-report", "log": "existing.log"}
    if recorded:
        attempt["dependencies"] = dep
    path = tmp_path / "successor_jobs.json"
    g._save(path, {"report": [attempt]})

    def scheduler(cmd, **opts):
        if cmd[0] == "qselect":
            assert cmd[-1] == "existing-report"
            stdout = "22.gadi"
        else:
            assert cmd == ["qstat", "-f", "22.gadi"]
            stdout = (
                "Job Id: 22.gadi\n    job_state = Q\n    depend = afterok:"
                + ":".join(dep)
            )
        return SimpleNamespace(returncode=0, stderr="", stdout=stdout)

    monkeypatch.setattr(pbs, "_pbs", scheduler)
    monkeypatch.setattr(g.campaign, "_pbs", scheduler)
    result = g._report_dependencies(
        tmp_path,
        fields,
        scores,
        dep[:1],
        lambda *a, **k: pytest.fail("The live flat report covers every dependency"),
    )
    assert result == "22.gadi"
    saved = g.campaign._read(path)["report"][0]
    assert saved["job_id"] == result
    assert set(saved.get("dependencies", saved.get("verified_dependencies"))) == set(
        dep
    )


def test_join_job_needs_no_runtime_or_native_archive(tmp_path):
    """A released afterok join can exit before loading any runtime or opening fields."""
    script = Path(__file__).with_name("island_distilled_gadi.pbs")
    env = {"PATH": os.environ["PATH"], "PC_DISTILLED_TASK": "report_join_0_1"}
    subprocess.run(["bash", script], cwd=tmp_path, env=env, check=True)
