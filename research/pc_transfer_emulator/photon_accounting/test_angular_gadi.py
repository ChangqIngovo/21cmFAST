"""Verify six-case PBS dispatch and selection of the archived 96-direction fields."""

import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from . import angular_gadi as angular
from . import path_scan_gadi as scheduler


@pytest.mark.parametrize("explicit", [False, True])
@pytest.mark.parametrize(
    ("action", "module"),
    [("morphology", "angular_morphology"), ("xhi", "angular_xhi_report")],
)
def test_postprocessing_reads_the_completed_run(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    explicit: bool,
    action: str,
    module: str,
) -> None:
    """Select the completed 384-direction fields independently of checkout HEAD."""
    expected = tmp_path / (
        "selected-run" if explicit else "c11b5bfc4d17b0123763996bdc88bfeb7cf508af"
    )
    args = ["angular_gadi", action]
    if explicit:
        args.extend(["--work", str(expected)])
    monkeypatch.setenv("USER", "gadi-test")
    monkeypatch.setenv("PC_ANGULAR_ROOT", str(tmp_path))
    monkeypatch.setattr(angular.sys, "argv", args)
    seen = []
    monkeypatch.setattr(f"{__package__}.{module}.report_{action}", seen.append)
    angular.main()
    assert seen == [expected]


def test_angular_submission_pins_archive_and_resumes_jobs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Submit just the six refined arms and reuse their PBS or completed receipts."""
    scan = tmp_path / angular.SCAN_COMMIT
    work = tmp_path / "worker_commit"
    parent = tmp_path / "runtime"
    matched = tmp_path / "matched"
    scan.mkdir()
    parent.mkdir()
    manifest = {"commit": scan.name, "parent": str(parent), "matched": str(matched)}
    (scan / "campaign.json").write_text(json.dumps(manifest))
    (scan / "summary.json").write_text(json.dumps({"complete": True, "completed": 72}))
    for name in (
        "runtime.env",
        "python_path.txt",
        "compiler_path.txt",
        "native_source_path.txt",
    ):
        (parent / name).touch()
    checked = []
    monkeypatch.setattr(angular, "check_baseline", lambda *key: checked.append(key))
    for seed, z, slope in angular.CASES.values():
        native = matched / "native" / f"fid_{slope}" / f"seed{seed}" / f"z{z:g}"
        native.mkdir(parents=True)
        for name in ("match.json", "stock_receipt.json", "native.npz"):
            (native / name).touch()
    calls = []

    def submit(argv: list[str], **kwargs: Any) -> SimpleNamespace:
        calls.append((argv, kwargs))
        return SimpleNamespace(stdout=f"{len(calls)}.gadi-pbs", stderr="", returncode=0)

    monkeypatch.setattr(scheduler, "_pbs", submit)
    monkeypatch.setattr(scheduler, "current_job", lambda attempt: attempt.get("job_id"))
    monkeypatch.setattr(
        scheduler.subprocess, "check_output", lambda *_a, **_kw: "pinned PBS"
    )
    monkeypatch.setattr(angular, "_report", lambda *_a, **_kw: None)
    angular._submit(tmp_path, work, scan)
    assert len(checked) == len(calls) == 6
    assert {call[1]["env"]["PC_PATH_CASE"] for call in calls} == set(angular.CASES)
    assert all(call[1]["env"]["PC_PATH_DRIVER"] == "angular_gadi" for call in calls)
    assert all(call[1]["env"]["PC_PATH_PARENT"] == str(parent) for call in calls)
    assert all(call[1]["input"] == "pinned PBS" for call in calls)
    assert json.loads((work / "campaign.json").read_text())["scan"] == str(scan)
    angular._submit(tmp_path, work, scan)
    assert len(calls) == 6
    manifest["commit"] = "stale"
    (scan / "campaign.json").write_text(json.dumps(manifest))
    with pytest.raises(ValueError, match="path scan"):
        angular._submit(tmp_path, work, scan)
