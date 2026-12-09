"""The optional Gadi sparse audit uses matched focal references and per-pulse accounting."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from . import island_sparse_gadi as gadi


def test_focal_pulse_endpoints_and_pair(tmp_path, monkeypatch):
    """Exercise the real serial solver for 32 pulses, both angular controls and signed outputs."""
    keys = []

    def source(study, raw, arm):
        c = np.ones((4,) * 3)
        s = np.linspace(0.01, 0.2, c.size).reshape(c.shape) * (
            1 if arm == "falling" else 2
        )
        x = 1 - s
        coords = (
            {"island": [[0, 1, 2]], "shell": [[2, 1, 0]]} if arm == "rising" else {}
        )
        keys.append(arm)
        return s, c, x, x, x, {"escaped": 0.0, "pending": 0.0}, coords

    monkeypatch.setattr(gadi, "_references", source)
    out = tmp_path / "audit"
    for arm in gadi.ARMS:
        gadi.run(tmp_path, tmp_path, out, arm, "revision")
        row = gadi._receipt(out, arm, "revision")
        assert row["score"]["scientific_pass"]
        assert row["completed_doses"] == 32
        assert gadi._checkpoint(out / arm / "pulse.npz") == 32
        assert len(row["escaped_per_H_by_dose"]) == 32
        assert row["reference_pending_per_H"] == 0.0
        assert max(row["relative_photon_residual_by_dose"]) < 1e-12
        if arm == "rising":
            assert (
                row["focal_regions"]["island"]["cells"][0]["sparse_abs_delta"] < 1e-12
            )
        gadi.run(tmp_path, tmp_path, out, arm, "revision")
    assert keys == list(gadi.ARMS)
    result = gadi.summary(out, "revision")
    assert result["all_field_and_slope_checks_pass"]
    assert result["slope"]["volume"]["rising_minus_falling_pp"] < 0
    damaged = out / "rising" / "xHI.npz"
    np.savez(damaged, xHI=np.ones((4,) * 3))
    with pytest.raises(ValueError, match="Changed sparse neutral"):
        gadi._receipt(out, "rising", "revision")


def test_focal_submit_cannot_schedule_long_path_teachers(tmp_path, monkeypatch):
    """Verify the historical teacher submits only a missing 8L arm into its original campaign."""
    study = tmp_path / gadi.teachers.STUDY_COMMIT
    study.mkdir()
    (study / "campaign.json").write_text(json.dumps({"commit": study.name}))
    fine = tmp_path / "fine"
    monkeypatch.setattr(
        gadi.teachers, "_ready", lambda st, root, arm, p: arm == "rising" and p == 8
    )
    monkeypatch.setattr(
        gadi.teachers.subprocess, "check_output", lambda *a, **kw: "script"
    )
    calls = []

    def qsub(cmd, **kw):
        calls.append(kw["env"])
        return SimpleNamespace(returncode=0, stdout="123.gadi", stderr="")

    monkeypatch.setattr(gadi.teachers, "_pbs", qsub)
    selection = (("rising", 8), ("falling", 8))
    gadi.teachers.submit(tmp_path, "pin", study, fine, cases=selection)
    assert [(env["PC_PATH_ARM"], env["PC_PATH_PERIODS"]) for env in calls] == [
        ("falling", "8")
    ]
    monkeypatch.setattr(gadi.teachers, "_ready", lambda *a: True)
    gadi.teachers.submit(tmp_path, "pin", study, fine, cases=selection)
    assert len(calls) == 1


def test_progress_requires_both_fine_labels_and_both_sparse_results(
    tmp_path, monkeypatch
):
    """A pre-existing 8L fine field needs no new transport."""
    monkeypatch.setattr(
        gadi.teachers, "_ready", lambda st, root, arm, p: arm == "rising"
    )
    remaining = gadi.progress(tmp_path, tmp_path / "fine", tmp_path / "out", "rev")
    assert {k for _, k in remaining} == {"falling_8", "pulse_rising", "pulse_falling"}
