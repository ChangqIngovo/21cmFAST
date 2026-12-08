"""Regression cases for matched-path identities, paired slopes and neutral masks."""

import csv
from itertools import product
from pathlib import Path

import numpy as np
import pytest

from . import final_teacher_check as previous
from . import path_scan_report as report


def _make_scan(tmp_path, monkeypatch):
    """Create two revisions with matched inputs on a small grid."""
    monkeypatch.setattr(report, "SEEDS", (123,))
    monkeypatch.setattr(report, "EPOCHS", (6.4,))
    monkeypatch.setattr(report, "GEOMETRY", {"dimension": 8})
    periods = (1, 2, 3, 4)
    work = tmp_path / "new_revision"
    old = tmp_path / "archive_revision"
    folders = {}
    for slope, p in product(report.SLOPES, periods):
        revision = old if p < 3 else work
        folder = revision / f"seed123_z6.4_{slope}_p{p}"
        folders[123, 6.4, slope, p] = folder
        folder.mkdir(parents=True)
        xhi = np.zeros((8,) * 3)
        xhi[0, 1, 2] = 1.0
        if slope == "rising":
            xhi[1, 1, 2] = 1.0
        if p == 1:
            xhi = np.roll(xhi, 2, axis=0)
        packed = np.packbits(xhi > 0.9)
        identity = {
            "seed": 123,
            "z": 6.4,
            "slope": slope,
            "case": folder.name,
            "commit": revision.name,
            "settings": [p, 96, 32],
            "kernel": revision.name,
            "arrays": {"c": "density", "s": slope},
            "archive_sha256": slope,
            "ic_sha256": "initial",
            "target_archive_sha256": "photons",
        }
        row = {
            "identity": identity,
            "xHI_volume": xhi.mean(),
            "xHI_mass": xhi.mean(),
            "mean_B": xhi.mean(),
            "core_sha256": previous._digest(packed),
            "strong_neutral_cells": int((xhi > 0.9).sum()),
            "spectra": previous.spectra.spectra(xhi, np.ones_like(xhi)),
            "emitted_per_H": 1.0,
            "boundary_per_H": xhi.mean(),
            "pending_per_H": 0.0,
            "relative_photon_residual": 0.0,
        }
        previous.write(
            folder / "result.json", dict(row, checksum=previous._checksum(row))
        )
        previous.archive(folder / "core.npz", core=packed)
    return work, periods, folders


def test_report_observes_neutral_locations_and_longest_triplet(tmp_path, monkeypatch):
    """Distinguish a displaced mask from a stable tail, including cumulative drift."""
    work, periods, folders = _make_scan(tmp_path, monkeypatch)
    data = report.write_report(work, periods, folders)
    assert data["complete"]
    assert data["expected"] == data["completed"] == 8
    assert data["terminal_stability_passed"]
    paired = data["terminal_comparisons"][0]
    assert paired["terminal_volume_sign"] == "unresolved"
    assert (
        paired["volume_response_pp"]
        == paired["mass_response_pp"]
        == [100 / 512] * len(periods)
    )
    assert paired["min_core_precision"] == paired["min_core_recall"] == 1
    assert paired["max_primary_fractional_power_error"] == 0
    assert paired["max_primary_normalized_fractional_power_error"] == 0
    with (work / "path_comparisons.csv").open() as stream:
        comparisons = list(csv.DictReader(stream))
    assert len(comparisons) == 2 * 6
    assert {
        float(row["core_iou"]) for row in comparisons if row["from_periods"] == "1"
    } == {0}
    assert {
        float(row["core_iou"]) for row in comparisons if row["from_periods"] == "2"
    } == {1}
    with (work / "slope_response.csv").open() as stream:
        assert all(
            float(r["rising_minus_falling_volume_pp"]) == pytest.approx(100 / 512)
            for r in csv.DictReader(stream)
        )

    # Two changes of 0.6 pp must not hide a 1.2 pp cumulative change across the tail.
    for p in (3, 4):
        path = folders[123, 6.4, "rising", p] / "result.json"
        row = previous._read(path)
        row["xHI_volume"] += 0.006 * (p - 2)
        previous.write(path, dict(row, checksum=previous._checksum(row)))
    tail = report.write_report(work, periods, folders)
    assert not tail["terminal_stability_passed"]
    assert tail["terminal_comparisons"][0][
        "max_abs_volume_response_change_pp"
    ] == pytest.approx(1.2)


@pytest.mark.parametrize("error", ["missing", "source", "ledger", "mask", "budget"])
def test_reject_partial_and_unmatched_evidence(tmp_path, monkeypatch, error):
    """Require all expected results, matched inputs, inventories and masks."""
    work, periods, folders = _make_scan(tmp_path, monkeypatch)
    path = folders[123, 6.4, "rising", 4] / "result.json"
    if error == "missing":
        path.unlink()
        result = report.write_report(work, periods, folders)
        assert result["completed"] == 7
        assert not result["complete"]
        assert "terminal_stability_passed" not in result
        return
    row = previous._read(path)
    if error == "source":
        row["identity"]["arrays"]["s"] = "wrong source"
    elif error == "ledger":
        row["boundary_per_H"] += 0.3
    elif error == "mask":
        row["strong_neutral_cells"] += 1
    else:
        row["emitted_per_H"] += 0.1
        row["boundary_per_H"] += 0.1
    previous.write(path, dict(row, checksum=previous._checksum(row)))
    with pytest.raises(
        ValueError,
        match={
            "source": "input fields",
            "ledger": "photon inventory",
            "mask": "neutral-core",
            "budget": "Unmatched",
        }[error],
    ):
        report.write_report(work, periods, folders)


def test_fully_ionized_endpoint_has_undefined_power_and_overlap(tmp_path, monkeypatch):
    """Two empty masks pass the endpoint check with undefined IoU and power ratios."""
    work, periods, folders = _make_scan(tmp_path, monkeypatch)
    xhi = np.zeros((8,) * 3)
    core = np.packbits(xhi > 0.9)
    for folder in folders.values():
        path = folder / "result.json"
        row = previous._read(path)
        row.update(
            xHI_volume=0,
            xHI_mass=0,
            mean_B=0,
            strong_neutral_cells=0,
            boundary_per_H=0,
            spectra=previous.spectra.spectra(xhi, np.ones_like(xhi)),
            core_sha256=previous._digest(core),
        )
        previous.write(path, dict(row, checksum=previous._checksum(row)))
        previous.archive(folder / "core.npz", core=core)

    result = report.write_report(work, periods, folders)
    assert result["terminal_stability_passed"]
    paired = result["terminal_comparisons"][0]
    assert paired["strict_power_applicable"] == 0
    assert paired["min_core_precision"] is None
    assert paired["min_core_recall"] is None
    assert paired["max_primary_fractional_power_error"] is None
    assert paired["max_primary_normalized_fractional_power_error"] is None
    with (work / "path_comparisons.csv").open() as stream:
        assert all(
            row["core_iou"] == row["strict_power_pass"] == ""
            for row in csv.DictReader(stream)
        )


@pytest.mark.parametrize(
    ("raw_ratio", "normalized_ratio", "passes"),
    [(1.04, 1.03, True), (1.06, 1.02, False), (1.02, 1.06, False)],
)
def test_path_scan_uses_five_percent_for_both_power_measures(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    raw_ratio: float,
    normalized_ratio: float,
    passes: bool,
) -> None:
    """Apply both shell bounds to the field and terminal agreement verdicts."""
    work, periods, folders = _make_scan(tmp_path, monkeypatch)
    path = folders[123, 6.4, "rising", 4] / "result.json"
    row = previous._read(path)
    row["spectra"]["delta2_B"] = [p * raw_ratio for p in row["spectra"]["delta2_B"]]
    row["mean_B"] *= (raw_ratio / normalized_ratio) ** 0.5
    previous.write(path, dict(row, checksum=previous._checksum(row)))

    result = report.write_report(work, periods, folders)
    assert result["primary_fractional_power_tolerance"] == 0.05
    assert result["terminal_stability_passed"] is passes
    with (work / "path_comparisons.csv").open() as stream:
        last = next(
            row
            for row in csv.DictReader(stream)
            if (row["slope"], row["from_periods"], row["to_periods"])
            == ("rising", "3", "4")
        )
    assert last["core_pass"] == last["endpoint_pass"] == "True"
    assert last["strict_power_pass"] == "False"
    assert last["field_pass"] == last["both_primary_power_pass_5pct"] == str(passes)
