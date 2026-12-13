"""Threshold distances on saved singleton forecasts with paired teachers."""

import json
from pathlib import Path

import numpy as np
import pytest

from . import island_crossing_report as report
from .island_score import _islands


def test_boundaries_and_stability(tmp_path: Path) -> None:
    """Distinguish abs(delta) from the two margins and honour periodic faces."""
    t = np.zeros((16,) * 3)
    p = np.zeros_like(t)
    t[0, 0, 0] = 0.97
    p[0, 0, [0, -1]] = 0.92  # Attached across a periodic face.
    t[2, 2, 2] = p[2, 2, 2] = 0.99
    t[4, 4, 4], p[4, 4, 4] = 0.92, 0.88
    t[6, 6, 6], p[6, 6, 6] = 0.98, 0.87
    t[8, 8, 8], p[8, 8, 8] = 0.901, 0.6
    t[10, 10, 10], p[10, 10, 10] = 0.93, 0.90
    t[12, 12, 12], p[12, 12, 12] = 0.9, 0.92
    t[14, 14, 14], p[14, 14, 14] = 0.8, 0.93
    c = t.copy()
    c[8, 8, 9] = 0.99  # Neighbour excludes this miss from the stable subset.
    c[6, 6, 6] = 0.9
    empty = np.zeros_like(t)
    cases = {
        (4, "falling"): (None, None, c, t),
        (4, "rising"): (None, None, empty, empty),
    }
    np.savez(tmp_path / "4_falling_candidate.npz", xHI=p)
    np.savez(tmp_path / "4_rising_candidate.npz", xHI=empty)
    result = report.write_report(tmp_path, cases, ("candidate",))
    assert json.loads(json.dumps(result, allow_nan=False)) == result
    group = result["candidate"]
    row = group["falling"]
    assert group["both"] == row
    assert group["rising"]["missed_1"]["count"] == 0
    assert row["stable_total"] == 4
    assert row["stable_recovered"] == row["stable_attached"] == 1
    assert row["missed_1"] == {
        "count": 4,
        "pred_0p02": 2,
        "pred_0p03": 3,
        "true_0p02": 2,
        "both_0p02": 1,
        "over_0p1": 2,
    }
    assert row["stable_missed_1"] == {
        "count": 2,
        "pred_0p02": 2,
        "pred_0p03": 2,
        "true_0p02": 1,
        "both_0p02": 1,
        "over_0p1": 0,
    }
    assert row["false_1"] == {
        "count": 2,
        "pred_0p02": 1,
        "pred_0p03": 2,
        "true_0p02": 1,
        "both_0p02": 1,
        "over_0p1": 1,
    }
    assert "projection" in (tmp_path / "crossings.txt").read_text()


def test_multiple_seeds_agree_with_island_counts(tmp_path: Path) -> None:
    """Compare all reductions to independent six-connected component counts."""
    rng = np.random.default_rng(196)
    cases = {}
    modes = ("a", "b")
    expected = {}
    for seed in (7, 9):
        for arm in ("falling", "rising"):
            t = rng.random((12,) * 3)
            c = np.clip(t + rng.normal(scale=0.035, size=t.shape), 0, 1)
            cases[seed, arm] = (None, None, c, t)
            for mode in modes:
                p = np.clip(
                    t + rng.normal(scale=0.05 if mode == "a" else 0.16, size=t.shape),
                    0,
                    1,
                )
                np.savez(tmp_path / f"{seed}_{arm}_{mode}.npz", xHI=p)
                expected[seed, arm, mode] = _islands(p > 0.9, t > 0.9, c > 0.9)[
                    "by_size"
                ][0]
    results = report.write_report(tmp_path, cases, modes)
    for mode in modes:
        for arm, row in results[mode].items():
            fields = [
                v
                for (_, a, m), v in expected.items()
                if mode == m and arm in (a, "both")
            ]
            assert row["missed_1"]["count"] == sum(v["missed_islands"] for v in fields)
            assert row["false_1"]["count"] == sum(v["false_islands"] for v in fields)
            assert row["stable_total"] == sum(
                v["stable_teacher_islands"] for v in fields
            )
            assert row["stable_recovered"] == sum(
                v["stable_teacher_islands_recovered"] for v in fields
            )
            assert (
                row["stable_total"]
                == row["stable_recovered"]
                + row["stable_attached"]
                + row["stable_missed_1"]["count"]
            )


def test_invalid_prediction_preserves_existing_report(tmp_path: Path) -> None:
    """Refuse missing or invalid held-out predictions before replacing an audit."""
    target = tmp_path / "crossings.txt"
    target.write_text("prior")
    t = np.zeros((8,) * 3)
    cases = {(1, arm): (None, None, t, t) for arm in ("falling", "rising")}
    np.savez(tmp_path / "1_falling_a.npz", xHI=t)
    with pytest.raises(FileNotFoundError):
        report.write_report(tmp_path, cases, ("a",))
    np.savez(tmp_path / "1_rising_a.npz", xHI=t + np.nan)
    with pytest.raises(ValueError, match="xHI"):
        report.write_report(tmp_path, cases, ("a",))
    assert target.read_text() == "prior"
