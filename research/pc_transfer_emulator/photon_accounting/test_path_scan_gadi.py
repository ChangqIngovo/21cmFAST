"""Validate resumable submission without an installed PBS server."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from . import path_scan_gadi as gadi


def test_submit_reuses_results_and_live_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Dispatch each unfinished case once and resume an expired PBS allocation."""
    work = tmp_path / "new"
    base = tmp_path / "archive"
    cases = {str(length): (1, 6.4, "rising", length) for length in (3, 4)}
    folders = {key: work / case for case, key in cases.items()}
    design = {"commit": work.name, "parent": "/runtime", "base": str(base)}
    monkeypatch.setattr(gadi, "NEW_CASES", cases)
    monkeypatch.setattr(gadi, "case_folders", lambda *_: folders)
    monkeypatch.setattr(gadi, "_preflight", lambda *_: design)
    monkeypatch.setattr(gadi.subprocess, "check_output", lambda *a, **k: "script")
    monkeypatch.setattr(gadi, "_show_report", lambda *_: None)
    live = set()
    submitted = []

    def qsub(argv: list[str], **kwargs: Any) -> SimpleNamespace:
        assert argv[0] == "qsub"
        assert kwargs["input"] == "script"
        submitted.append(kwargs["env"]["PC_PATH_CASE"])
        job_id = f"{len(submitted)}.gadi-pbs"
        live.add(job_id)
        return SimpleNamespace(stdout=job_id, stderr="", returncode=0)

    monkeypatch.setattr(gadi, "_pbs", qsub)
    monkeypatch.setattr(gadi, "current_job", lambda attempt: attempt["job_id"] in live)
    gadi._submit(tmp_path, work, base)
    gadi._submit(tmp_path, work, base)
    assert submitted == ["3", "4"]

    # First case finished, second lost its PBS allocation and must resume.
    live.clear()
    done = folders[cases["3"]] / "result.json"
    done.parent.mkdir()
    done.write_text("{}")
    checked = []
    monkeypatch.setattr(gadi, "_read", checked.append)
    gadi._submit(tmp_path, work, base)
    assert checked == [done]
    assert submitted == ["3", "4", "4"]


def test_preflight_accepts_negative_scientific_verdict_and_checks_revision(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Allow completed unconverged runs and reject records from another revision."""
    base, work, matched, parent = (
        tmp_path / name for name in ("base", "new", "matched", "runtime")
    )
    base.mkdir()
    parent.mkdir()
    (base / "campaign.json").write_text(
        json.dumps(
            {"commit": gadi.BASE_COMMIT, "parent": str(parent), "matched": str(matched)}
        )
    )
    (base / "summary.json").write_text(
        '{"complete": true, "completed": 48, "all_checks_passed": false}'
    )
    for filename in (
        "runtime.env",
        "python_path.txt",
        "native_source_path.txt",
        "compiler_path.txt",
    ):
        (parent / filename).touch()
    native = matched / "native/fid_rising/seed1/z6.4"
    native.mkdir(parents=True)
    for filename in ("native.npz", "match.json", "stock_receipt.json"):
        (native / filename).touch()
    record = {"identity": {"commit": gadi.BASE_COMMIT}}
    monkeypatch.setattr(gadi, "_record", lambda *_: record)
    monkeypatch.setattr(gadi, "case_folders", lambda *_: {(1, 6.4, "rising", 1): base})
    assert gadi._preflight(work, base)["matched"] == str(matched)
    record["identity"]["commit"] = "changed"
    with pytest.raises(ValueError, match="Wrong archived revision"):
        gadi._preflight(work, base)


def test_plot_action_uses_archived_reports(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """Render central slices and give the standalone command when matplotlib is missing."""
    root = tmp_path / "results"
    work = root / "abc"
    work.mkdir(parents=True)
    (work / "campaign.json").write_text(json.dumps({"base": str(tmp_path / "archive")}))
    (work / "summary.json").write_text('{"complete": true}')
    monkeypatch.setenv("PC_PATH_ROOT", str(root))
    monkeypatch.setenv("USER", "test")
    monkeypatch.setattr(gadi.subprocess, "check_output", lambda *_a, **_kw: "abc")
    monkeypatch.setattr(gadi.sys, "argv", ["path_scan_gadi", "plot"])
    monkeypatch.setattr(gadi.importlib.util, "find_spec", lambda _: None)
    with pytest.raises(SystemExit):
        gadi.main()
    assert "--slices" in capsys.readouterr().err
    monkeypatch.setattr(gadi.importlib.util, "find_spec", lambda _: object())
    calls = []
    monkeypatch.setattr(gadi.subprocess, "run", lambda argv, **_kw: calls.append(argv))
    gadi.main()
    assert calls[0][-2:] == [str(work), "--slices"]


def test_status_can_rescore_an_earlier_commit(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Read the archived work directory after pulling a report-only update."""
    work = tmp_path / "old"
    work.mkdir()
    (work / "campaign.json").write_text(json.dumps({"base": str(tmp_path / "base")}))
    monkeypatch.setattr(
        gadi.sys, "argv", ["path_scan_gadi", "status", "--work", str(work)]
    )
    monkeypatch.setattr(gadi.subprocess, "check_output", lambda *_a, **_kw: "new")
    monkeypatch.setenv("USER", "test")
    calls = []
    monkeypatch.setattr(gadi, "_show_report", lambda *args: calls.append(args))
    gadi.main()
    assert calls == [(work, tmp_path / "base")]
