"""Exercise partial, endpoint and completed paired validation receipts."""

import csv
import json

import numpy as np
import pytest

from . import island_validation_report as report
from . import island_validation_score as score


def _pair(z, *, stopped=True, ionized=False):
    fields = {}
    for arm, offset in (("falling", 0.0), ("rising", 0.1)):
        x = np.zeros((8,) * 3)
        if not ionized:
            x[0, 0, 0] = 1
            x[1:, :, :] = offset
        field = score.field(
            x,
            {"onset_stopped": stopped, "reserve": 0, "timing": {"graph_seconds": 0.2}},
            1 - x,
            np.ones_like(x),
            x,
            x,
            redshift=z,
            box_len=16,
        )
        fields[arm] = {**field, "seconds": 1.5 + offset}
    return {
        "fields": fields,
        "response": score.pair(fields["falling"], fields["rising"]),
    }


def _save(work, case, group, z, **kwargs):
    record = {
        "case": case,
        "group": group,
        "revision": "demo",
        "metadata": {"seed": 107031, "ic": 3200, "redshift": z},
        "models": {report.CANDIDATE: _pair(z, **kwargs), "control": _pair(z)},
    }
    (work / "results").mkdir(exist_ok=True)
    (work / "results" / f"{case}.json").write_text(json.dumps(record))


def _table(work, stem):
    with (work / f"{stem}.csv").open() as f:
        return list(csv.DictReader(f))


def test_fluence_separate_from_field_gates(tmp_path):
    """An inverted fluence response remains visible even with perfect scores."""
    plan = {"revision": "demo", "cases": ["real", "native_16_1"]}
    _save(tmp_path, "real", "L256", 6.5)
    _save(tmp_path, "native_16_1", "native_16", 6.5)
    path = tmp_path / "results" / "native_16_1.json"
    row = json.loads(path.read_text())
    row["metadata"]["robustness"] = {
        arm: {report.CANDIDATE: {"pass": i == 0}}
        for i, arm in enumerate(("falling", "rising"))
    }
    path.write_text(json.dumps(row))
    report.write(tmp_path, plan)
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert summary["candidate_passed"]
    assert summary["fluence_tests_passed"] == 1
    assert not summary["all_required_checks_passed"]
    assert len(_table(tmp_path, "robustness")) == 2


def test_campaign(tmp_path):
    """Keep stale failures, controls and undefined shell ratios out of verdicts."""
    plan = {"cases": ["late", "native", "main"], "revision": "demo"}
    (tmp_path / "failures").mkdir()
    (tmp_path / "failures" / "main.json").write_text("{}")
    _save(tmp_path, "native", "native_16", 6.5)
    report.write(tmp_path, plan)
    receipt = json.loads((tmp_path / "summary.json").read_text())
    assert receipt["missing"] == ["late", "main"]
    assert receipt["failed"] == ["main"]
    assert not receipt["candidate_passed"]
    assert not receipt["complete"]
    assert {r["response_type"] for r in _table(tmp_path, "responses")} == {
        "synthetic_concentration"
    }

    _save(tmp_path, "late", "L256", 6.4, ionized=True)
    _save(tmp_path, "main", "L256", 6.5, stopped=False)
    report.write(tmp_path, plan)
    receipt = json.loads((tmp_path / "summary.json").read_text())
    assert receipt["completed"] == 3
    assert not receipt["failed"]
    assert receipt["complete"]
    assert not receipt["candidate_passed"]
    assert receipt["groups"]["L256"]["control"]["all_checks_passed"]
    stats = receipt["groups"]["L256"][report.CANDIDATE]
    assert stats["gate_passes"]["onset"] == 2
    assert stats["stable_total"] == stats["stable_recovered"] == 2
    assert (
        stats["primary_fully_defined_fields"] == stats["primary_measured_passes"] == 2
    )
    assert stats["median_seconds"] == pytest.approx(1.55)
    assert stats["volume_sign_agree_pairs"] == stats["volume_sign_resolved_pairs"] == 1
    late = receipt["by_redshift"]["L256"]["6.4"][report.CANDIDATE]
    assert late["primary_raw_max"] is None
    assert not late["primary_applicable_fields"]
    assert len(_table(tmp_path, "fields")) == len(_table(tmp_path, "timing")) == 12
    assert (
        len(_table(tmp_path, "by_redshift")) == len(_table(tmp_path, "responses")) == 6
    )
    assert len(_table(tmp_path, "topology")) == 60
    assert _table(tmp_path, "power")[0]["signed_raw"] == ""
    assert "3/3 cases" in (tmp_path / "overview.txt").read_text()

    _save(tmp_path, "main", "L256", 6.5)
    report.write(tmp_path, plan)
    assert json.loads((tmp_path / "summary.json").read_text())["candidate_passed"]


def test_revision_and_plan(tmp_path):
    """Refuse mismatched inputs and leave the preceding report intact."""
    _save(tmp_path, "sparse", "sparse_32", 6.5)
    plan = {"cases": ["sparse"], "revision": "demo"}
    report.write(tmp_path, plan)
    before = (tmp_path / "summary.json").read_text()
    assert not json.loads(before)["candidate_passed"]
    with pytest.raises(ValueError, match="revision"):
        report.write(tmp_path, dict(plan, revision="wrong"))
    with pytest.raises(ValueError, match="unique"):
        report.write(tmp_path, dict(plan, cases=["sparse", "sparse"]))
    with pytest.raises(ValueError, match="Physical pair"):
        report.write(tmp_path, dict(plan, physical={"sparse": [107031, 6.5]}))
    assert (tmp_path / "summary.json").read_text() == before


def test_reference_timing(tmp_path):
    """Identify cache readback and separate synthetic reference sensitivities."""
    plan = {
        "revision": "demo",
        "cases": ["main", "sparse"],
        "physical": {"main": [107031, 6.5]},
    }
    ref = {
        "settings": [8, 96, 32],
        "elapsed_seconds": 7.1,
        "cached": True,
        "method": "archived_native",
        "escaped": 0.1,
        "pending": 0.001,
        "reserve_per_H": 0.0001,
        "relative_photon_residual": 1e-16,
        "field_sha256": "sample",
        "path": "sample",
    }
    physical = {"96": ref, "384": dict(ref, cached=False, settings=[8, 384, 32])}
    synthetic = {
        "reference": {"seconds": 1.2},
        "controls": {"angle96": {"relative_to_8L384_32": {"mae": 0.002}}},
    }
    for case, group, info in (
        ("main", "L256", physical),
        ("sparse", "sparse_32", synthetic),
    ):
        _save(tmp_path, case, group, 6.5)
        path = tmp_path / "results" / f"{case}.json"
        record = json.loads(path.read_text())
        record["metadata"]["references"] = {"falling": info, "rising": info}
        if group == "L256":
            record["unpaired_controls"] = {
                "rising": {"extra_vs1536": _pair(6.5)["fields"]["rising"]}
            }
        path.write_text(json.dumps(record))
    report.write(tmp_path, plan)
    rows = _table(tmp_path, "references")
    assert len(rows) == 4
    assert rows[0]["timing_scope"] == "readback"
    assert rows[1]["timing_scope"] == "compute_and_read"
    assert rows[1]["elapsed_seconds"] == "7.1"
    assert _table(tmp_path, "synthetic_controls")[0]["mae"] == "0.002"
    assert sum(r["paired"] == "False" for r in _table(tmp_path, "fields")) == 1
    assert len(_table(tmp_path, "responses")) == 4
    assert len(_table(tmp_path, "history")) == 8
    assert _table(tmp_path, "crossings")[0]["prediction_status"] == "unavailable"
