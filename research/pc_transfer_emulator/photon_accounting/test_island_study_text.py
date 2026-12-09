"""Check the interpretation printed for angular and blind island measurements."""

import json
from pathlib import Path

import pytest

from .island_study_text import write_results


@pytest.mark.parametrize("selected", ["frozen", "island_weighted"])
def test_results_record_cohort_and_blind_outcome(tmp_path: Path, selected: str) -> None:
    """Show fixed coordinates, model selection, blind controls and missing metrics."""
    block = {
        "steps": [
            {"mean_reference": 0.957, "mean_refined": 0.209, "mae": 0.748},
            {"mean_reference": 0.209, "mean_refined": 0.190, "mae": 0.024},
        ],
        "mae_change_ratio": 0.024 / 0.748,
        "strong_neutral_cells_by_directions": {1536: 0},
        "cells": [{}] * 48,
    }
    convergence = {
        "focus": {
            "island": block,
            "shell": dict(block, cells=[{}] * 110, mae_change_ratio=None),
        },
    }
    power = {
        "max_primary_fractional_power_error": 0.053,
        "max_primary_normalized_fractional_power_error": None,
        "both_primary_power_pass_5pct": False,
    }
    mask = {"precision": 0.8, "recall": None, "pass_95pct": False}
    counts = {
        "teacher_islands": 4,
        "stable_teacher_islands": 3,
        "stable_teacher_islands_recovered": 2,
        "false_islands": 1,
    }
    base = {
        "fields": 2,
        "passing_fields": 0,
        "passing_slope_pairs": 1,
        "paired_volume_response_pp": [
            {
                "seed": 17,
                "teacher_pp": 0.2,
                "predicted_pp": 0.3,
                "delta_pp": 0.1,
                "pass": True,
            }
        ],
        "mean_field_mae": 0.05,
        "stable_island_recall": 2 / 3,
        "island_counts": counts,
        "max_relative_photon_residual": 1e-16,
    }
    rows = [
        {
            "seed": 17,
            "slope": slope,
            "variant": variant,
            "score": {
                "mae": 0.05,
                "power": power,
                "mask": mask,
                "islands": counts,
                "uncertain_mask": {"cells": 2},
            },
            "teacher_step": {
                "mae": 0.013,
                "mask": dict(mask, recall=0.9),
                "power": power,
            },
        }
        for slope in ("falling", "rising")
        for variant in dict.fromkeys(("frozen", selected))
    ]
    summary = {
        "complete": True,
        "redshift": 6.5,
        "periods": 8,
        "selected_variant": selected,
        "blind": {"frozen": base, selected: base},
        "blind_numeric_targets_met": False,
        "blind_additional_stable_islands_recovered": 0,
        "blind_additional_false_islands": 0,
        "blind_improved_recovery_without_more_false_islands": False,
        "split_seeds": {"train": [1, 2], "validation": [4], "blind": [17]},
        "focus_emulator_file": "focus_emulator.json",
    }
    prediction = {"predicted_mean": 0.1234, "mae_to_384": 0.03, "mae_to_1536": 0.04}
    forecast = {
        "forecasts": {
            v: {"island": prediction, "shell": prediction} for v in summary["blind"]
        }
    }
    (tmp_path / "focus_emulator.json").write_text(json.dumps(forecast))
    write_results(tmp_path, summary, convergence, rows)
    content = (tmp_path / "study_results.md").read_text()
    for word in (
        "48",
        "110",
        "0.190",
        "0.1234",
        "未定义",
        "frozen",
        "5.30%",
        "17",
        "falling",
        "rising",
        "5.44%",
        selected,
        "1536",
        "384",
        "未通过",
    ):
        assert word in content
    assert content.count("| 17 | rising | 冻结基线") == 1
