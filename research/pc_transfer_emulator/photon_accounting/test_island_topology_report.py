"""Check the topology report against the actual periodic island scorer."""

import json
from pathlib import Path

import numpy as np
import pytest

from . import island_topology_report as report
from .island_score import _islands


def _fold(*pairs: tuple) -> dict:
    cases = {}
    for seed, pair in enumerate(pairs):
        fields = {}
        for arm, (pred, fine, coarse) in zip(("falling", "rising"), pair, strict=True):
            obj = _islands(pred, fine, coarse)
            fields[arm] = {
                k: obj[k] for k in ("by_size", "false_islands", "missed_islands")
            }
        cases[str(seed)] = {"baseline": {"fields": fields}}
    return cases


def _singletons(n: int, missed: int) -> tuple:
    fine = np.zeros((18,) * 3, dtype=bool)
    fine[::3, ::3, ::3] = True
    indices = np.flatnonzero(fine)
    fine.ravel()[indices[n:]] = False
    pred = fine.copy()
    pred.ravel()[indices[:missed]] = False
    return pred, fine, fine


def test_separate_zero_overlap_and_attachment(tmp_path: Path) -> None:
    """Classify exact, absent and one-to-two overlaps in either direction."""
    fine = np.zeros((16,) * 3, dtype=bool)
    pred = np.zeros_like(fine)
    fine[1:10:3, 1, 0] = True
    pred[1, 1, 0] = True
    pred[7, 1, [0, -1]] = True  # A two-cell component across the seam.
    fine[10, 1, :2] = True
    pred[10, 1, 0] = True
    pred[13, 1, 0] = True
    fine[2, 5, :8] = True
    pred[2, 9, :8] = True
    coarse = fine.copy()
    coarse[4, 1, 0] = False
    cases = _fold(((pred, fine, coarse), _singletons(0, 0)))
    data = report.write_report(tmp_path, cases)
    assert json.loads(json.dumps(data, allow_nan=False)) == data
    mode = data["baseline"]
    row = mode["fields"]["0"]["falling"]
    assert row == mode["totals"]
    assert row["matched_1"] == row["missed_1"] == row["attached_1"] == 1
    assert row["false_1"] == row["detached_1"] == 1
    assert row["false"] == row["missed"] == 2
    assert row["stable_recovered"] == 1
    assert row["stable_total"] == 4
    assert row["gap_95"] == 3
    assert row["unmatched_8plus"] == row["stable_lost_8plus"] == 1
    assert row["false_8plus"] == row["missed_8plus"] == 1
    assert mode["fields"]["0"]["rising"]["gap_95"] == 0
    text = (tmp_path / "topology.txt").read_text()
    assert "falling" in text
    assert "rising" in text
    assert "1/4" in text


def test_total_deficit_sums_individual_gaps(tmp_path: Path) -> None:
    """Disallow compensating a bad arm with an excess of other matches."""
    cases = _fold(
        (_singletons(20, 1), _singletons(20, 2)),
        (_singletons(21, 2), _singletons(50, 0)),
    )
    result = report.write_report(tmp_path, cases)["baseline"]
    assert result["fields"]["0"]["falling"]["gap_95"] == 0
    assert result["fields"]["1"]["falling"]["gap_95"] == 1
    assert result["totals"]["gap_95"] == 2
    assert result["totals"]["stable_recovered"] == 106


def test_reject_broken_counts_before_replacement(tmp_path: Path) -> None:
    """Keep a previously completed file intact if any field is invalid."""
    cases = _fold((_singletons(2, 1), _singletons(3, 2)))
    report.write_report(tmp_path, cases)
    before = (tmp_path / "topology.txt").read_bytes()
    cases["0"]["baseline"]["fields"]["rising"]["by_size"][0]["teacher_islands"] = 0
    with pytest.raises(ValueError, match="counts"):
        report.write_report(tmp_path, cases)
    assert (tmp_path / "topology.txt").read_bytes() == before


def test_prior_summary_cli(tmp_path: Path) -> None:
    """Analyze a completed summary without writes into its campaign."""
    cases = _fold((_singletons(1, 1), _singletons(0, 0)))
    path = tmp_path / "summary.json"
    contents = json.dumps({"complete": True, "folds": cases})
    path.write_text(contents)
    out = tmp_path / "diagnostics"
    with pytest.raises(ValueError, match="separate"):
        report._main([str(path), str(tmp_path)])
    report._main([str(path), str(out)])
    assert (out / "topology.txt").is_file()
    assert path.read_text() == contents
