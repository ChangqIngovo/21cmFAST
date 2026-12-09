"""Reconnect the PBS repair to a partially submitted scientific campaign."""

import json
import sys
from types import SimpleNamespace

import pytest

from . import island_pbs_submit as submit


def _args(root, action="spatial-submit"):
    return SimpleNamespace(
        root=root / "runs",
        repo=root / "repo",
        revision="hotfix",
        action=action,
        study=root / "study",
        angular=root / "angular",
    )


def _write(path, contents):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(contents))


def test_hotfix_reconnects_after_reference_submission_before_training(
    tmp_path, monkeypatch, capsys
):
    """Locate the earlier owner's queue even when it never reached the fit submission."""
    args = _args(tmp_path)
    monkeypatch.setattr(
        submit.subprocess, "check_output", lambda *a, **k: submit.PARALLEL_SPATIAL
    )
    prior = args.root / submit.PARALLEL_SPATIAL / "spatial"
    study = tmp_path / "original-study"
    _write(prior / "reference_plan.json", {"study": str(study)})
    _write(
        prior / "successor_jobs.json",
        {"reference_manifest": [{"job_id": "101.gadi-pbs"}]},
    )
    _write(study / "campaign.json", {"parent": "/g/data/qp00/recorded-runtime"})
    _write(args.angular / "campaign.json", {"parent": "/g/data/qp00/other-runtime"})
    assert submit.campaign_revision(args) == submit.PARALLEL_SPATIAL
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "submit",
            "--repo",
            str(args.repo),
            "--root",
            str(args.root),
            "--revision",
            args.revision,
            "--study",
            str(args.study),
            "--angular",
            str(args.angular),
            "--resolve-runtime",
            args.action,
        ],
    )
    submit.main()
    assert capsys.readouterr().out.strip() == "/g/data/qp00/recorded-runtime"
    assert not (args.root / args.revision).exists()


def test_earlier_spatial_owner_and_baseline_actions(tmp_path, monkeypatch):
    """Reuse an older training owner across the two known scheduler-only releases."""
    args = _args(tmp_path, "train-spatial")
    monkeypatch.setattr(
        submit.subprocess, "check_output", lambda *a, **k: submit.PARALLEL_SPATIAL
    )
    assert submit.campaign_revision(args) == args.revision
    prior = args.root / submit.PRIOR_SPATIAL / "spatial"
    _write(prior / "train" / "campaign.json", {"runtime": "/old/runtime"})
    assert submit.campaign_revision(args) == submit.PRIOR_SPATIAL
    assert str(submit._resolve_runtime(args)) == "/old/runtime"
    args.action = "train"
    assert submit.campaign_revision(args) == args.revision
    args.action = "spatial-status"
    newest = args.root / submit.PARALLEL_SPATIAL / "spatial"
    _write(newest / "late-only" / "successor_jobs.json", {})
    assert submit.campaign_revision(args) == submit.PARALLEL_SPATIAL
    _write(args.root / args.revision / "spatial" / "campaign.json", {})
    assert submit.campaign_revision(args) == args.revision


@pytest.mark.parametrize("parent", ["other", f"{submit.PARALLEL_SPATIAL} other"])
def test_unrelated_commit_does_not_claim_running_jobs(tmp_path, monkeypatch, parent):
    """An unrelated scientific commit or merge must start its own output tree."""
    args = _args(tmp_path)
    _write(args.root / submit.PARALLEL_SPATIAL / "spatial" / "successor_jobs.json", {})
    monkeypatch.setattr(submit.subprocess, "check_output", lambda *a, **k: parent)
    assert submit.campaign_revision(args) == args.revision


def test_reset_owner_must_have_a_full_reference_plan(tmp_path, monkeypatch):
    """Require the full campaign directory when compatible runs have shared the branch."""
    args = _args(tmp_path, "spatial-reset")
    monkeypatch.setattr(
        submit.subprocess, "check_output", lambda *a, **k: submit.REPORT_REPAIR
    )
    first = args.root / submit.PRIOR_SPATIAL / "spatial"
    other = args.root / submit.REPORT_REPAIR / "spatial"
    _write(first / "reference_plan.json", {})
    _write(other / "train" / "campaign.json", {})
    assert submit.campaign_revision(args) == first.parent.name
    _write(other / "reference_plan.json", {})
    with pytest.raises(ValueError, match="Specify one existing"):
        submit.campaign_revision(args)
    args.forecast = [str(first)]
    assert submit.campaign_revision(args) == first.parent.name
    args.forecast = [str(first / "train")]
    with pytest.raises(ValueError, match="Specify one existing"):
        submit.campaign_revision(args)


def test_reset_verified_before_recovery_and_idempotent(tmp_path, monkeypatch):
    """A repeated command after a disconnect must not cancel the new workers."""
    from . import island_pbs_recovery as staged
    from . import island_pbs_reset as cancel

    output = tmp_path / "run" / "spatial"
    output.mkdir(parents=True)
    calls = []

    def cancel_jobs(out):
        assert out == output
        calls.append("cancel")
        if calls.count("cancel") == 1:
            raise RuntimeError("PBS unavailable")
        return output / "evidence.json"

    def recover(args, out):
        assert args.recovery_owner == out
        assert args.action == "spatial-submit"
        assert not args.forecast
        calls.append("recover")

    monkeypatch.setattr(cancel, "cancel_campaign", cancel_jobs)
    monkeypatch.setattr(staged, "recover", recover)
    args = _args(tmp_path, "spatial-reset")
    with pytest.raises(RuntimeError, match="unavailable"):
        submit._recover_campaign(args, output)
    assert submit.read(output / "reset_status.json")["phase"] == "cancelling"
    for action in ("spatial-reset", "spatial-recover", "spatial-reset"):
        args.action = action
        submit._recover_campaign(args, output)
    assert calls == ["cancel", "cancel", "recover", "recover", "recover"]


def test_two_live_controllers_exclude_each_other(tmp_path):
    """Lock before performing any destructive or submitting operation."""
    with (
        submit._controller_lock(tmp_path),
        pytest.raises(SystemExit, match="already active"),
        submit._controller_lock(tmp_path),
    ):
        pytest.fail("another controller acquired the lock")
