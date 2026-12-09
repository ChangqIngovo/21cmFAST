"""Exercise path-length comparisons and their independent checkpoint ledger."""

import json
from itertools import combinations

import numpy as np
import pytest

from . import island_teacher_path_audit as path


def test_all_period_pairs_and_response_signs(tmp_path, monkeypatch):
    """All three domain pairs and both source placements appear with the correct signs."""
    c = np.ones((8,) * 3)
    s = c.copy()
    records = {}
    for arm in path.epochs.ARMS:
        for length in path.DEVELOPMENT_PERIODS:
            x = np.full_like(c, 0.30 if arm == "dense" else 0.20)
            x[0, 0, 0] = 0.98 if length == 8 else 0.4
            x[1, 0, 0] = 0.95
            records[arm, length] = x, {"escaped": float(np.sum(x)), "pending": 0.0}
    monkeypatch.setattr(path, "_inputs", lambda _, parent, arm: (s, c, records[arm, 8]))
    monkeypatch.setattr(path, "_identity", lambda source, arm, s, c, p: (arm, p))
    monkeypatch.setattr(path, "_state", lambda p, s, c, ident: records[ident])
    monkeypatch.setattr(
        path.teacher.solver, "build_identity", lambda **k: {"test": True}
    )
    result = path.report("controlled", tmp_path, tmp_path)
    saved = path.receipt.read_result(tmp_path / "controlled/path_stability.json")
    assert set(saved["domains"]["dense"]) == {"8", "12", "16", "24"}
    assert [(r["short"], r["long"]) for r in result["paired_response_changes"]] == list(
        combinations(path.DEVELOPMENT_PERIODS, 2)
    )
    assert result["paired_responses_pp"][8]["volume_xhi"] == pytest.approx(
        100 * 0.1 * (512 - 2) / 512
    )
    assert result["three_longest"]["periods"] == [12, 16, 24]
    assert result["three_longest"]["field_pairs"] == 6
    a, b, *_, last = result["field_comparisons"]["dense"]
    assert a["only_short"] == b["only_short"] == 1
    assert last["power"]["raw_max"] == pytest.approx(0.0)
    assert last["power"]["normalized_max"] == pytest.approx(0.0)
    assert last["grid_pass_95pct"]


def test_path_state_rejects_inconsistent_signed_ledger(tmp_path):
    """A valid checksum cannot compensate for a physically inconsistent escaped budget."""
    c = np.ones((8,) * 3)
    s = c.copy()
    ions = 0.75 * c
    ident = {"path": 12}
    state = {
        "identity": ident,
        "completed": 32,
        "escaped": float(c.size / 4),
        "pending": 0.0,
        "ions_sha256": path.teacher._digest(ions),
    }
    cp = tmp_path / "checkpoint.npz"
    np.savez(cp, ions=ions, state=json.dumps(path.receipt.signed(state)))
    x, _ = path._state(cp, s, c, ident)
    np.testing.assert_array_equal(x, c * 0.25)
    state["escaped"] += 1.0
    np.savez(cp, ions=ions, state=json.dumps(path.receipt.signed(state)))
    with pytest.raises(ValueError, match="photon ledger"):
        path._state(cp, s, c, ident)


def test_focal_dispatch_reuses_and_reattaches(tmp_path, monkeypatch):
    """The historical dispatcher skips signed fields and attaches to the same finite job set."""
    from types import SimpleNamespace

    from . import island_teacher_path_gadi as gadi

    study = tmp_path / gadi.STUDY_COMMIT
    study.mkdir()
    (study / "campaign.json").write_text(json.dumps({"commit": study.name}))
    output = tmp_path / "out"
    existing = [("rising", 8)]
    submitted = []
    monkeypatch.setattr(gadi, "_ready", lambda st, w, arm, p: (arm, p) in existing)
    monkeypatch.setattr(gadi, "current_job", lambda record: record["job_id"])
    monkeypatch.setattr(gadi.subprocess, "check_output", lambda *a, **kw: "PBS script")

    def qsub(cmd, **kwargs):
        env = kwargs["env"]
        submitted.append(
            (env["PC_PATH_ACTION"], env.get("PC_PATH_ARM"), env.get("PC_PATH_PERIODS"))
        )
        return SimpleNamespace(returncode=0, stdout=f"{len(submitted)}.gadi", stderr="")

    monkeypatch.setattr(gadi, "_pbs", qsub)
    gadi.submit(tmp_path, "rev", study, output)
    assert len(submitted) == 5
    assert ("run", "rising", "8") not in submitted
    gadi.submit(tmp_path, "rev", study, output)
    assert len(submitted) == 5
    existing.extend(gadi.CASES)
    gadi.submit(tmp_path, "rev", study, output)
    assert len(submitted) == 5
    monkeypatch.setattr(
        gadi,
        "current_job",
        lambda record: record["job_id"] if "/report." in record["log"] else None,
    )
    gadi.submit(tmp_path, "rev", study, output)
    assert submitted[-1] == ("report", None, None)
    gadi.submit(tmp_path, "rev", study, output)
    assert len(submitted) == 6


def test_registered_controlled_sources_stay_separate():
    """Development has a fourth path length. The reserved source keeps a separate seed."""
    assert path._case("controlled", "dense") == (94788011, 16.0)
    assert path._case("controlled_confirm", "dense") == (94788173, 16.0)
    assert path.PERIODS == (8, 12, 16)
    assert path.DEVELOPMENT_PERIODS == (8, 12, 16, 24)


def test_signed_completed_dose_is_reused_after_worker_interrupt(tmp_path):
    """Recover a final checkpoint written just before a worker lost its allocation."""
    from . import island_teacher_path_gadi as gadi

    dest = tmp_path / "historical" / "rising" / "path12"
    dest.mkdir(parents=True)
    ident = {
        "cohort": "historical",
        "seed": 107097,
        "arm": "rising",
        "z": 6.5,
        "periods": 12,
        "directions": 1536,
        "doses": 32,
    }
    ions = np.ones((4,) * 3)
    state = {
        "identity": ident,
        "completed": 31,
        "ions_sha256": path.teacher._digest(ions),
    }
    cp = dest / "checkpoint.npz"
    np.savez(cp, state=json.dumps(path.receipt.signed(state)))
    assert not gadi._ready(tmp_path, tmp_path, "rising", 12)
    state["completed"] = 32
    signed = path.receipt.signed(state)
    np.savez(cp, ions=ions, state=json.dumps(signed))
    assert gadi._ready(tmp_path, tmp_path, "rising", 12)
    signed["identity"]["seed"] = 107137
    np.savez(cp, ions=ions, state=json.dumps(signed))
    with pytest.raises(ValueError, match="Invalid focal dose"):
        gadi._ready(tmp_path, tmp_path, "rising", 12)
