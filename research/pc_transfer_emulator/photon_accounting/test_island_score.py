"""Check blind island metrics against periodic configurations with known overlaps."""

import json

import numpy as np
import pytest

from .island_score import score_fields


def test_stability_support_and_disjoint_islands() -> None:
    """Evaluate the full fine mask and the subset on which the two teachers agree."""
    fine = np.zeros((8, 8, 8))
    fine[[0, 7], 1, 1] = fine[3, 3, 3] = 0.98
    coarse = fine.copy()
    coarse[3, 3, 3] = 0.4
    pred = coarse.copy()
    pred[7, 1, 1] = 0.9
    pred[2, 6, 5] = 0.95
    result = score_fields(pred, fine, coarse, np.ones_like(fine))
    assert (result["mask"]["tp"], result["mask"]["fp"], result["mask"]["fn"]) == (
        1,
        1,
        2,
    )
    assert result["stable_mask"]["cells"] == 511
    assert result["stable_mask"]["fn"] == 1
    assert result["uncertain_mask"]["mae"] == pytest.approx(0.58)
    objects = result["islands"]
    assert objects["teacher_islands"] == 2
    assert objects["predicted_islands"] == 2
    assert objects["missed_islands"] == objects["false_islands"] == 1
    # Half of the single cross-boundary island is recovered; strict IoU > 0.5 excludes it.
    assert objects["stable_teacher_islands"] == 1
    assert (
        objects["matched_iou_gt_half"]
        == objects["stable_teacher_islands_recovered"]
        == 0
    )
    assert sum(row["teacher_islands"] for row in objects["by_size"]) == 2
    assert result["displacements"]["teacher_only"]["within_one_cell"] == 1
    json.dumps(result, allow_nan=False)


def test_split_and_merge_track_distinct_positive_overlaps() -> None:
    """A split and a merge preserve some cells without one-to-one island recovery."""
    fine = np.zeros((8, 8, 8))
    fine[1:6, 1, 1] = 1
    fine[[1, 3], 6, 4] = 1
    pred = fine.copy()
    pred[3, 1, 1], pred[2, 6, 4] = 0, 1
    result = score_fields(pred, fine, fine, np.ones_like(fine))["islands"]
    assert result["split_teacher_islands"] == result["merged_predicted_islands"] == 1
    assert result["missed_islands"] == result["false_islands"] == 0
    assert result["stable_teacher_islands"] == 3
    assert result["stable_teacher_islands_recovered"] == 0


def test_power_scaling_continuous_errors_and_endpoints() -> None:
    """Preserve raw power and mean-normalized power as separate observables."""
    fine = np.random.default_rng(6).uniform(0.0, 1.0, (8, 8, 8))
    pred = fine * 0.5
    result = score_fields(pred, fine, fine, np.ones_like(fine))
    assert result["mae"] == pytest.approx(fine.mean() / 2)
    assert result["power"]["max_primary_fractional_power_error"] == pytest.approx(0.75)
    assert result["power"][
        "max_primary_normalized_fractional_power_error"
    ] == pytest.approx(0.0)
    assert result["power"]["shells"][0]["raw_ratio"] == pytest.approx(0.25)
    empty = fine * 0
    result = score_fields(empty, empty, empty, np.ones_like(fine))
    assert result["power"]["both_primary_power_pass_5pct"] is None
    assert result["mask"]["iou"] is None
    assert result["uncertain_mask"]["mae"] is None
    assert result["islands"]["stable_teacher_islands"] == 0
    json.dumps(result, allow_nan=False)
    with pytest.raises(ValueError, match="finite"):
        score_fields(fine, np.nan * fine, fine, fine)
    with pytest.raises(ValueError, match="shared grid"):
        score_fields(fine, fine, fine, np.ones((9, 9, 9)))
