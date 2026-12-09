"""Test agreement statistics for clustered scales and for complete ionization."""

from pathlib import Path

import numpy as np
import pytest

from research.pc_transfer_emulator.validated.run import write

from . import island_scale_diagnostics as diagnostics
from . import island_v3_gadi_data as data
from . import island_v3_study as study


def _scored(zero: bool = False) -> dict:
    c = np.ones((8,) * 3)
    field = np.zeros_like(c)
    if not zero:
        field[1:4, 2, 2] = 1
        field[7, 4, 5] = 0.95
    predicted = field.copy()
    if not zero:
        predicted[7, 4, 5] = 0.85
    s = 1.0 - predicted
    return study.assess(
        predicted, field, field, s, c, 6.5, 16, {"predicted_unabsorbed": 0.0}, 0.0
    )


def test_exact_object_sizes_and_undefined_shells() -> None:
    """Use actual component volumes and keep completed references out of spectral medians."""
    measured = _scored()
    finished = _scored(zero=True)
    result = diagnostics.summarize([("partial", measured), ("finished", finished)])
    assert result["fields"] == 2
    assert result["exact_size_fields"] == 2
    by_count = {r["cells"]: r for r in result["exact_object_sizes"]}
    assert by_count[1]["stable_teacher_islands_recovered"] == 0
    assert by_count[3]["stable_teacher_islands_recovered"] == 1
    assert result["model"]["roundoff_reference_fields"] == 1
    assert result["model"]["fields_with_defined_raw_shell"] == 1
    assert (
        result["model"]["median_per_field_worst_raw_error"]
        == measured["power"]["raw_max"]
    )
    assert result["model"]["fields_with_jointly_defined_shell"] == 1
    assert result["model"]["median_per_field_worst_raw_or_normalized_error"] == max(
        measured["power"]["raw_max"], measured["power"]["normalized_max"]
    )
    bands = result["model"]["bands"]
    bins = measured["power"]["bins"]
    assert sum(v["finite_raw_shells"] for v in bands) == sum(
        b["signed_raw"] is not None for b in bins
    )
    assert sum(v["undefined_raw_shells"] for v in bands) == len(
        finished["power"]["bins"]
    )
    assert result["native_384_vs_1536"]["fields_passing_power"] == 2
    assert result["native_384_vs_1536"]["bands"][-1][
        "median_absolute_raw_error"
    ] == pytest.approx(0)


def test_legacy_rows_exclude_unknown_exact_sizes_and_read_signed_gadi(
    tmp_path: Path,
) -> None:
    """Older archives retain binned counts, and a replaced score must fail authentication."""
    measured = _scored()
    del measured["islands"]["by_exact_size"]
    folder = tmp_path / "scores"
    folder.mkdir()
    path = folder / "f.json"
    record = {
        "case": ["validation", 1, "dense", 6.5, 8],
        "identity": {"parent": 1},
        "methods": {"distilled": measured},
    }
    write(path, data.signed(record))
    result = diagnostics.summarize(diagnostics.read_directory(tmp_path, "distilled"))
    assert result["fields"] == 1
    assert result["exact_size_fields"] == 0
    assert result["objects_by_size"][0]["stable_teacher_islands"] == 1
    assert diagnostics.summarize([("one", measured)])["exact_object_sizes"] == []
    path.write_text(path.read_text().replace("validation", "changed"))
    with pytest.raises(ValueError, match="Changed"):
        list(diagnostics.read_directory(tmp_path, "distilled"))
