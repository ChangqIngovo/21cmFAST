"""Case-bounded, authenticated independent inventory jobs."""

import json
from types import SimpleNamespace

import pytest

from . import neutral_inventory_submit as submit


def test_pbs_reattach_and_source_bound_reuse(tmp_path, monkeypatch):
    """One job per case and a completed audit bound to its originating signed coeval."""
    study, work, audit = (tmp_path / name for name in ("study", "work", "audit"))
    study.mkdir()
    work.mkdir()
    (study / "campaign.json").write_text(json.dumps({"parent": str(study)}))
    case = (43, 3.0, "rising")
    monkeypatch.setattr(submit.subprocess, "check_output", lambda *a, **kw: "script")
    allocation = SimpleNamespace(returncode=0, stdout="123.gadi", stderr="")
    calls = []
    monkeypatch.setattr(
        submit, "_pbs", lambda cmd, **kw: calls.append(cmd) or allocation
    )
    monkeypatch.setattr(submit, "current_job", lambda row: row["job_id"])
    args = (tmp_path, study, work, audit, "rev", case)
    assert "Submitted" in submit._submit_one(*args)
    assert "Active" in submit._submit_one(*args)
    assert len(calls) == 1
    monkeypatch.setattr(submit, "current_job", lambda row: None)
    with pytest.raises(RuntimeError, match="stopped"):
        submit._submit_one(*args)
    assert "Submitted" in submit._submit_one(*args, retry=True)
    row = {"native_sha256": "native", "ic_sha256": "phase"}
    src = {"arms": {"rising": row}}
    (work / "selection.json").write_text(
        json.dumps(submit.data.signed({"name": "model"}))
    )
    selection_hash = submit.engine.pilot._checksum({"name": "model"})
    monkeypatch.setattr(submit.engine, "_candidates", lambda *a: [(case, src)])
    identity = {
        "seed": 43,
        "redshift": 3.0,
        "slope": "rising",
        **row,
        "selection_sha256": selection_hash,
        "signed_raw_score_sha256": submit.engine.pilot._checksum(src),
        "box_cMpc": 256.0,
        "periods": 8,
        "directions": 1536,
        "doses": 32,
    }
    result = submit._output_dir(study, work, audit, "rev", case) / "result.json"
    result.write_text(json.dumps(submit.data.signed({"identity": identity})))
    assert "Complete" in submit._submit_one(*args)
    identity["seed"] = 44
    result.write_text(json.dumps(submit.data.signed({"identity": identity})))
    with pytest.raises(ValueError, match="identities differ"):
        submit._submit_one(*args)
    assert len(calls) == 2


def test_launcher_forbids_output_nesting(tmp_path):
    """Keep independent numerical trials out of the raw production archive."""
    with pytest.raises(ValueError, match="outside"):
        submit._output_dir(
            tmp_path / "study",
            tmp_path / "work",
            tmp_path / "work",
            "rev",
            (4, 3.0, "falling"),
        )


def test_stage_preserves_pinned_source_bytes(tmp_path):
    """A changed scientific source at the audit commit cannot enter the original scorer."""
    import subprocess
    from pathlib import Path

    repo = tmp_path / "git"
    root = repo / "research/pc_transfer_emulator/photon_accounting"
    root.mkdir(parents=True)
    (repo / "tools").mkdir()
    (repo / "tools/validate_lagrangian_slope.py").write_bytes(b"# parent native")
    subprocess.run(["git", "init", "-q", repo], check=True)
    science = root / "island_v3_study.py"
    science.write_bytes(b"# pinned source")

    def commit():
        subprocess.run(["git", "add", "."], cwd=repo, check=True)
        subprocess.run(
            [
                "git",
                "-c",
                "user.name=test",
                "-c",
                "user.email=test@example.com",
                "commit",
                "-qm",
                "fixture",
            ],
            cwd=repo,
            check=True,
        )
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=repo, text=True
        ).strip()

    parent = commit()
    science.write_bytes(b"# successor source")
    for stem in ("audit", "gadi", "submit"):
        (root / f"neutral_inventory_{stem}.py").write_text(stem)
    audit = commit()
    dest = tmp_path / "replay"
    dest.mkdir()
    subprocess.run(
        [
            "bash",
            Path(submit.__file__).with_name("neutral_inventory_stage.sh"),
            repo,
            parent,
            audit,
            dest,
        ],
        check=True,
    )
    staged = dest / root.relative_to(repo)
    assert (staged / science.name).read_bytes() == b"# pinned source"
    assert sorted(f.read_text() for f in staged.glob("neutral_inventory*.py")) == [
        "audit",
        "gadi",
        "submit",
    ]
