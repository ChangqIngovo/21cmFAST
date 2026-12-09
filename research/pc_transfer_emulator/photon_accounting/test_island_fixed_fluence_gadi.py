"""The optional frozen-quantum Gadi experiment compares five amplitudes on each native source."""

import json

import numpy as np
import pytest

from . import island_fixed_fluence_gadi as fixed


def test_two_arm_fixed_comparison_and_source_authentication(tmp_path, monkeypatch):
    """Run real forecasts, read all five fields, and reject unmatched initial conditions."""

    def sources(study, fine, arm):
        c = np.ones((4,) * 3)
        s = np.linspace(0.01, 0.2, c.size).reshape(c.shape) * (
            1 if arm == "falling" else 2
        )
        x = 1 - s
        coords = (
            {"island": [[0, 1, 2]], "shell": [[2, 0, 3]]} if arm == "rising" else {}
        )
        return s, c, x, x, x, {"escaped": 0.0, "pending": 0.0}, coords

    monkeypatch.setattr(fixed.original, "_references", sources)
    monkeypatch.setattr(
        fixed,
        "_case_ids",
        lambda st, a: {
            "initial_density_sha256": "ic",
            "target_archive_sha256": "flat",
            "archive_sha256": a,
        },
    )
    output = tmp_path / "fixed"
    for arm in fixed.data.ARMS:
        fixed.run(tmp_path, tmp_path, output, "rev", arm)
        row = fixed._read(output, arm, "rev")
        assert row["central_score"]["scientific_pass"]
        assert row["fluence_response"]["pass"]
        assert row["completed_knot"] >= 2
        assert row["resumed_after_knot"] is None
        assert [r["scale"] for r in row["scaled_ledgers"]] == list(fixed.SCALES)
        assert (
            max(abs(r["measured_residual_per_H"]) for r in row["scaled_ledgers"])
            < 2e-13
        )
        if arm == "rising":
            point = row["focal_regions"]["island"]["cells"][0]
            assert point["central_abs_delta"] < 2e-13
            assert len(point["xHI_by_scale"]) == 5
        path = output / arm / "result.json"
        path.unlink()
        fixed.run(tmp_path, tmp_path, output, "rev", arm)
        assert (
            fixed._read(output, arm, "rev")["resumed_after_knot"]
            == row["completed_knot"]
        )
    paired = fixed.pair(output, "rev")
    assert paired["all_measured_checks_pass"]
    assert paired["slope"]["mass"]["rising_minus_falling_pp"] < 0
    row = fixed._read(output, "rising", "rev")
    row["matched_native"]["initial_density_sha256"] = "different"
    (output / "rising" / "result.json").write_text(json.dumps(fixed.data.signed(row)))
    with pytest.raises(ValueError, match="share their IC"):
        fixed.pair(output, "rev")


def test_submit_reuses_pending_8l_without_acquiring_or_restarting_teachers(
    tmp_path, monkeypatch
):
    """Both new allocations share an already submitted reference only on the missing arm."""
    study = tmp_path / "study"
    study.mkdir()
    (study / "campaign.json").write_text(json.dumps({"parent": "runtime"}))
    fine = tmp_path / "fine"
    fine.mkdir()
    monkeypatch.setattr(
        fixed.original.teachers, "_ready", lambda st, w, arm, p: arm == "rising"
    )
    queued = []
    monkeypatch.setattr(
        fixed.jobs,
        "_launch",
        lambda repo, rev, owner, name, worker, env, deps: queued.append((name, deps)),
    )
    monkeypatch.setattr(fixed.jobs, "current_job", lambda rec: rec["job_id"])
    out = tmp_path / "fixed"
    with pytest.raises(ValueError, match="No signed or running"):
        fixed.submit(tmp_path, study, fine, out, "rev")
    assert not queued
    (fine / "jobs.json").write_text(json.dumps({"falling_8": [{"job_id": "11.gadi"}]}))
    fixed.submit(tmp_path, study, fine, out, "rev")
    assert sorted(queued) == [("fixed_falling", ["11.gadi"]), ("fixed_rising", [])]
