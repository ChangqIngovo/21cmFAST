"""Exercise campaign cancellation against a simulated PBS job history."""

import json
from types import SimpleNamespace

import pytest

from . import island_pbs_reset as reset


def test_reset_scopes_to_both_attempts_and_preserves_shared_jobs(tmp_path, monkeypatch):
    """Delete consumers first, recover a lost ID, save prior failures and spare outsiders."""
    out = tmp_path / "abc" / "spatial"
    out.mkdir(parents=True)
    study, work = tmp_path / "study", tmp_path / reset.gadi.PARENT
    previous = tmp_path / reset.gadi.REFERENCE
    paths = {
        "study": str(study),
        "work": str(work),
        "previous": str(previous),
        "fine": str(tmp_path / "fine"),
        "coarse": str(tmp_path / "coarse"),
    }
    (out / "reference_plan.json").write_text(json.dumps(reset.gadi.data.signed(paths)))
    (out / "campaign.json").write_text(
        json.dumps(
            reset.gadi.data.signed(
                dict(
                    paths,
                    trained=str(out / "train"),
                    multi_epoch=True,
                    spatial=True,
                    revision="abc",
                )
            )
        )
    )
    unrelated = tmp_path / "untouched.npz"
    unrelated.write_bytes(b"field")
    saved, queue = {}, {}

    def add(owner, registry, task, n, *, acknowledged=True, state="H", **attrs):
        path = owner / registry
        rows = saved.setdefault(path, {}).setdefault(task, [])
        jid = f"{n}.gadi"
        name = f"ix{n:012d}"
        row = {"name": name, "log": str(owner / "logs" / f"{task}.{len(rows) + 1}.log")}
        if acknowledged:
            row["job_id"] = jid
        rows.append(row)
        queue[jid] = dict(
            Job_Name=name,
            Job_Owner="me@gadi",
            Output_Path=f"gadi:{row['log']}",
            job_state=state,
            **attrs,
        )
        return jid

    task = reset.gadi.case_id(next(reset.gadi.cases(True)))
    # The shared training job is also promised to an external forecast job.
    train = add(
        out / "train",
        "successor_jobs.json",
        "standalone_fit",
        1,
        depend="afterok:8.gadi",
    )
    original = add(study, "jobs.json", reset.refs.original.FOCUS_CASE, 8, state="R")
    add(out, "successor_jobs.json", task, 2, depend="afterok:1.gadi@pbs:4.gadi@pbs")
    add(
        out,
        "successor_jobs.json",
        task,
        3,
        acknowledged=False,
        depend="afterok:1.gadi:4.gadi",
    )
    add(previous, "successor_jobs.json", "fit", 4)
    add(out, "successor_jobs.json", "report", 5, depend="afterok:3.gadi")
    add(
        out,
        "successor_jobs.json",
        "reference_manifest",
        6,
        state="F",
        Exit_status=27,
        comment="runtime failure",
    )
    add(previous, "successor_jobs.json", "independent_front_study", 7)
    queue["9[].gadi"] = {
        "Job_Name": "external",
        "job_state": "Q",
        "depend": f"afterok:{train}",
    }
    # This job has already left even PBS historical storage.
    add(out, "successor_jobs.json", "adopt", 10)
    del queue["10.gadi"]
    for path, data in saved.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))
    calls = []

    def submit(cmd):
        if cmd[:2] == ["qselect", "-u"]:
            assert cmd[2] == "me"
            return result(
                " ".join(j for j, row in queue.items() if row["job_state"] != "F")
            )
        if cmd[0] == "qstat":
            assert cmd[1:4] == ["-xf", "-F", "json"]
            ids = cmd[4:]
            missing = set(ids) - queue.keys()
            return result(
                json.dumps({"Jobs": {i: queue[i] for i in ids if i in queue}}),
                "\n".join(f"qstat: Unknown Job Id {i}" for i in missing),
                int(bool(missing)),
            )
        assert cmd[:2] == ["qdel", "-Wsuppress_email=-1"]
        ids = cmd[2:]
        assert ids
        calls.append(set(ids))
        for jid in ids:
            queue[jid]["job_state"] = "F"
        return result("")

    monkeypatch.setattr(reset, "_pbs", submit)
    monkeypatch.setattr(reset.getpass, "getuser", lambda: "me")
    note = json.loads(reset.cancel_campaign(out).read_text())
    assert calls == [{"5.gadi", "2.gadi"}, {"3.gadi"}, {"4.gadi"}]
    assert note["retained_for_other_jobs"] == [train, original]
    assert note["failures"][0]["Exit_status"] == 27
    assert note["failures"][0]["job_id"] == "6.gadi"
    assert "7.gadi" not in note["cancelled_candidates"]
    assert unrelated.read_bytes() == b"field"
    calls.clear()
    reset.cancel_campaign(out)
    assert not calls


def result(stdout, stderr="", returncode=0):
    """Model one text PBS command result."""
    return SimpleNamespace(stdout=stdout, stderr=stderr, returncode=returncode)


@pytest.mark.parametrize(
    "raw",
    [
        result("", "qstat: cannot connect to server", 1),
        result('{"Jobs":{}}', "", 0),
        result("", "qstat: Unknown Job Id 31.gadi", 1),
    ],
)
def test_qstat_uncertainty_stops_reset(monkeypatch, raw):
    """Never interpret missing PBS evidence as a verified termination."""
    monkeypatch.setattr(reset, "_pbs", lambda cmd: raw)
    with pytest.raises(RuntimeError, match="qstat"):
        reset._query(["30.gadi"])


def test_refuse_reused_or_foreign_pbs_identity(monkeypatch):
    """A stale job ID or an unrelated logfile cannot authorize deletion."""
    row = {
        "Job_Name": "ixname",
        "Job_Owner": "other@gadi",
        "Output_Path": "gadi:/wrong",
        "job_state": "Q",
    }
    monkeypatch.setattr(reset, "_pbs", lambda cmd: result("1.gadi"))
    monkeypatch.setattr(reset, "_query", lambda ids: {"1.gadi": row})
    with pytest.raises(RuntimeError, match="mismatch"):
        reset._inventory({"ixname": {"job_id": "1.gadi", "log": "/expected"}}, "me")


def test_delete_race_waits_for_other_accepted_jobs(monkeypatch):
    """One ended member must not interrupt an asynchronously exiting batch."""
    monkeypatch.setattr(
        reset, "_pbs", lambda cmd: result("", "qdel: Unknown Job Id 11.gadi", 1)
    )
    queries = iter(({"12.gadi": {"job_state": "R"}}, {"12.gadi": {"job_state": "F"}}))
    monkeypatch.setattr(reset, "_query", lambda ids: next(queries))
    monkeypatch.setattr(reset.time, "sleep", lambda delay: None)
    reset._cancel(["11.gadi", "12.gadi"])
    assert next(queries, None) is None


def test_older_qdel_client_can_cancel_without_mail_option(monkeypatch):
    """Use owner deletion when a legacy client rejects the optional mail setting."""
    calls = []

    def delete(cmd):
        calls.append(cmd)
        return result("", "usage: qdel job ...", 2) if len(calls) == 1 else result("")

    monkeypatch.setattr(reset, "_pbs", delete)
    monkeypatch.setattr(reset, "_query", lambda jobs: {})
    reset._cancel(["12.gadi"])
    assert calls == [["qdel", "-Wsuppress_email=-1", "12.gadi"], ["qdel", "12.gadi"]]
