"""Tests for continuous angular differences and threshold crossings."""

import json

import numpy as np
import pytest

from .angular_xhi_metrics import compare_fields, region_stats


def test_continuous_differences_and_threshold_scan() -> None:
    """Partition the full grid using the same strict threshold as the solver."""
    x96 = np.array([0.0, 0.3, 0.9, 0.91, 0.91, 0.98]).reshape(1, 2, 3)
    x384 = np.array([0.0, 0.5, 0.91, 0.9, 0.97, 0.98]).reshape(1, 2, 3)
    result = compare_fields(x96, x384)
    regions = result["regions"]
    assert [
        regions[k]["cells"] for k in ("neither", "both", "only_96", "only_384")
    ] == [2, 2, 1, 1]
    total = regions["all"]
    assert total["cells"] == 6
    assert total["unequal_cells"] == 4
    diff = x384 - x96
    np.testing.assert_allclose(
        [
            total["bias_384_minus_96"],
            total["mean_abs_delta"],
            total["rms_delta"],
            total["abs_delta_p50"],
            total["abs_delta_p95"],
            total["abs_delta_max"],
        ],
        [
            np.mean(diff),
            np.mean(abs(diff)),
            np.sqrt(np.mean(diff**2)),
            *np.percentile(abs(diff), [50, 95, 100]),
        ],
    )
    assert regions["only_96"]["bias_384_minus_96"] < 0
    assert regions["only_384"]["bias_384_minus_96"] > 0
    assert regions["only_96"]["x384"]["max"] == 0.9
    np.testing.assert_allclose(total["x96"]["p05"], np.percentile(x96, 5))
    assert [r["threshold"] for r in result["threshold_scan"]] == [0.85, 0.90, 0.95]
    for row in result["threshold_scan"]:
        a, b = x96 > row["threshold"], x384 > row["threshold"]
        assert row["shared_cells"] == np.count_nonzero(a & b)
        assert row["only_96_cells"] == np.count_nonzero(a & ~b)
        assert row["only_384_cells"] == np.count_nonzero(~a & b)
        assert row["neither_cells"] == np.count_nonzero(~a & ~b)
        assert row["iou"] == np.count_nonzero(a & b) / np.count_nonzero(a | b)


def test_tiny_changes_histogram_and_empty_regions() -> None:
    """Retain tiny nonzero differences and expose the upper bounds of magnitude bins."""
    values = np.array([0.0, np.nextafter(0.0, 1.0), 1.0e-6, 1.0e-2, 0.5, 1.0])
    row = region_stats(np.zeros_like(values), values)
    assert row["unequal_cells"] == 5
    histogram = row["abs_delta_histogram"]
    bins = histogram["upper_bounds_inclusive"]
    assert bins[-1] is None
    counts = histogram["counts"]
    for index, limit in enumerate(bins[:-1]):
        assert sum(counts[: index + 1]) == int(np.count_nonzero(values <= limit))
    assert sum(counts) == row["cells"]
    zeros = np.zeros((2, 2, 2))
    result = compare_fields(zeros, zeros)
    empty = result["regions"]["only_96"]
    assert empty["cells"] == 0
    assert empty["mean_abs_delta"] is None
    assert empty["x96"]["mean"] is None
    assert all(item["iou"] is None for item in result["threshold_scan"])
    assert result["regions"]["all"]["mean_abs_delta"] == 0.0
    json.dumps(result, allow_nan=False)


def test_unpaired_or_nonfinite_grid_is_rejected() -> None:
    """Avoid fabricating a difference via broadcasting or invalid checkpoint values."""
    with pytest.raises(ValueError, match="shape"):
        region_stats(np.ones(4), np.ones(1))
    with pytest.raises(ValueError, match="finite"):
        region_stats(np.array([np.nan]), np.zeros(1))
    with pytest.raises(ValueError, match="three-dimensional"):
        compare_fields(np.empty(0), np.empty(0))
