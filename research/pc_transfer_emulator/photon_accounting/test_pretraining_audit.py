"""Verify archived regressions and seed assignments for the L256 pilot."""

import csv
import gzip
import json

import pytest

from . import pretraining_audit as audit


@pytest.fixture(scope="module")
def history():
    """Read the independent history and photon-accounting records."""
    with gzip.open(
        audit.VERIFICATION / "continuous_history_native_N128.csv.gz", "rt"
    ) as stream:
        rows = list(csv.DictReader(stream))
    with (
        audit.HERE.parent / "budget_match/results_l256/budget_audit.csv"
    ).open() as stream:
        budgets = list(csv.DictReader(stream))
    return rows, budgets


def test_committed_references():
    """Recover the complete archive and the late matched-input counterexample."""
    result = audit.audit()
    assert result["history"]["coevals"] == 720
    collision = result["history"]["matched_closed_field_collision"]
    assert collision["finite_rising_minus_falling_percentage_points"] == pytest.approx(
        3.1020135, abs=1e-6
    )
    assert result["frozen_opacity_benchmark"]["coevals"] == 12


def test_rejects_duplicate_and_crossed_inputs(history):
    """Detect duplicate cases, unmatched absorbers and invalid photon counts."""
    rows, budgets = history
    with pytest.raises(ValueError, match="duplicate coeval"):
        audit.check_history([*rows[:-1], rows[0]], budgets)
    for column, value, message in (
        ("capacity_sha256", "other", "Different capacity"),
        ("finite_xV", "nan", "finite reference"),
        ("ledger", "nan", "photon budget"),
    ):
        with pytest.raises(ValueError, match=message):
            audit.check_history([{**rows[0], column: value}, *rows[1:]], budgets)


def test_rejects_bad_shell_with_passing_summary():
    """Check per-field shell errors even when the archived aggregate passes."""
    frozen = json.loads((audit.VERIFICATION / "finite_canonical_N128.json").read_text())
    frozen["fields"][0]["max_primary_normalized_fractional_power_error"] = 0.02
    with pytest.raises(ValueError, match="field benchmark failed"):
        audit.check_benchmark(frozen)


def test_split_assignments_and_actual_coverage(tmp_path):
    """Count repeated tiles once and reject aliasing across seed splits."""
    split_seeds = [s for seeds in audit.SPLITS.values() for s in seeds]
    assert len(set(split_seeds)) == len(split_seeds)
    assert audit.SPLITS["regression"] == audit.SEEDS
    assert not audit.check_split_manifest(None)["manifest_supplied"]
    train, blind = audit.SPLITS["train"][0], audit.SPLITS["blind"][0]
    path = tmp_path / "samples.csv"
    head = "seed,split,ic_sha256,z,case,tile\n"
    first = f"{train},train,{'a' * 64},7.5,matched_rising,1\n"
    other_tile = f"{train},train,{'a' * 64},7.5,matched_rising,2\n"
    second = f"{blind},blind,{'b' * 64},6.5,matched_falling,1\n"
    path.write_text(head + first + other_tile + second)
    result = audit.check_split_manifest(path)
    assert result["supplied_sample_rows"] == 3
    assert result["coeval_coverage_by_split"]["train"] == {"present": 1, "planned": 960}
    assert audit.SPLITS["validation"][0] in result["missing_planned_seeds"]
    for bad, reason in (
        (second.replace("blind", "train"), "split assignment"),
        (second.replace("b" * 64, "a" * 64), "multiple seeds"),
        (other_tile.replace("a" * 64, "c" * 64), "Inconsistent parent IC"),
        (second.replace("b" * 64, "bad"), "Invalid parent IC"),
    ):
        path.write_text(head + first + bad)
        with pytest.raises(ValueError, match=reason):
            audit.check_split_manifest(path)


def test_partial_manifest_and_known_regression_alias(tmp_path):
    """Distinguish seed-only coverage and reject reuse of an archived IC."""
    blind = audit.SPLITS["blind"][0]
    provenance = json.loads(
        (audit.VERIFICATION / "continuous_history_native_N128.json").read_text()
    )
    path = tmp_path / "samples.csv"
    path.write_text(f"seed,split,ic_sha256\n{blind},blind,{'a' * 64}\n")
    assert not audit.check_split_manifest(path)["coeval_coverage_assessed"]
    row = provenance["provenance"][0]
    path.write_text(f"seed,split,ic_sha256\n{blind},blind,{row['IC_sha256']}\n")
    with pytest.raises(ValueError, match="multiple seeds"):
        audit.check_split_manifest(path)
