"""Verify the 8L angular-refinement controls and their acceptance criteria."""

from pathlib import Path

import numpy as np
import pytest

from . import angular_check as angular
from . import final_teacher_check as teacher
from . import path_scan_report as path_report


def _cases(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple[Path, Path]:
    scan, work = tmp_path / angular.SCAN_COMMIT, tmp_path / "new"
    monkeypatch.setattr(path_report, "GEOMETRY", {"dimension": 8})
    for case, (seed, z, slope) in angular.CASES.items():
        for directions, folder in (
            (96, angular.baseline_folder(scan, seed, z, slope)),
            (384, work / case),
        ):
            xhi = np.zeros((8,) * 3)
            xhi[1, 2, 3] = 0.97
            if slope == "rising":
                xhi[3, 2, 1] = 0.7
            packed = np.packbits(xhi > 0.9)
            row = {
                "identity": {
                    "case": folder.name,
                    "commit": folder.parent.name,
                    "seed": seed,
                    "z": z,
                    "slope": slope,
                    "settings": [8, directions, 32],
                    "variant": "path8" if directions == 96 else angular.VARIANT,
                    "periodic_storage": "fundamental_box",
                    "kernel": "same",
                    "arrays": {"c": "density", "s": slope},
                    "archive_sha256": slope,
                    "ic_sha256": "ic",
                    "target_archive_sha256": "target",
                },
                "xHI_volume": float(xhi.mean()),
                "xHI_mass": float(xhi.mean()),
                "mean_B": float(xhi.mean()),
                "strong_neutral_cells": int((xhi > 0.9).sum()),
                "emitted_per_H": 1.0,
                "boundary_per_H": float(xhi.mean()),
                "pending_per_H": 0.0,
                "relative_photon_residual": 0.0,
                "core_sha256": teacher._digest(packed),
                "spectra": teacher.spectra.spectra(xhi, np.ones_like(xhi)),
            }
            teacher.archive(folder / "core.npz", core=packed)
            teacher.write(
                folder / "result.json", dict(row, checksum=teacher._checksum(row))
            )
    return work, scan


def test_worker_selects_one_refined_run(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Submit one folded eight-period worker at the refined angular sampling."""
    calls = []
    monkeypatch.setattr(
        teacher, "_run_settings", lambda *args, **kwargs: calls.append((args, kwargs))
    )
    case = next(iter(angular.CASES))
    seed, z, slope = angular.CASES[case]
    angular.run_case(tmp_path, tmp_path / "matched", case, 32)
    assert calls == [
        (
            (
                tmp_path,
                tmp_path / "matched",
                case,
                32,
                seed,
                z,
                slope,
                angular.VARIANT,
                (8, 384, 32),
            ),
            {"folded": True},
        )
    ]


def test_paired_report_and_incomplete_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Use all six fields, all three paired slope responses and a five percent bound."""
    work, scan = _cases(tmp_path, monkeypatch)
    case = next(iter(angular.CASES))
    path = work / case / "result.json"
    row = teacher._read(path)
    row["spectra"]["delta2_B"] = [p * 1.04 for p in row["spectra"]["delta2_B"]]
    teacher.write(path, dict(row, checksum=teacher._checksum(row)))
    info = angular.write_report(work, scan)
    assert info["completed"] == info["expected"] == len(info["fields"]) == 6
    assert info["all_checks_passed"]
    assert len(info["slopes"]) == 3
    assert all(pair["volume_response_change_pp"] == 0.0 for pair in info["slopes"])
    assert max(
        item["max_primary_fractional_power_error"] for item in info["fields"]
    ) == pytest.approx(0.04)
    row["mean_B"] /= 1.03
    teacher.write(path, dict(row, checksum=teacher._checksum(row)))
    assert not angular.write_report(work, scan)["all_fields_passed"]
    path.unlink()
    incomplete = angular.write_report(work, scan)
    assert incomplete["completed"] == 5
    assert incomplete["complete"] is False
    assert "all_checks_passed" not in incomplete


@pytest.mark.parametrize(
    "error", ["mask", "ledger", "source", "kernel", "settings", "threshold", "slope"]
)
def test_mismatches_and_resolution(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, error: str
) -> None:
    """Reject mismatched controls and detect spatial or slope changes with similar means."""
    work, scan = _cases(tmp_path, monkeypatch)
    name = next(iter(angular.CASES))
    path = work / name / "result.json"
    row = teacher._read(path)
    if error == "mask":
        row["core_sha256"] = "mismatch"
    elif error == "ledger":
        row["boundary_per_H"] += 0.1
    elif error == "source":
        row["identity"]["arrays"]["s"] = "different"
    elif error == "kernel":
        row["identity"]["kernel"] = "different"
    elif error == "settings":
        row["identity"]["settings"][2] = 64
    elif error == "slope":
        row["xHI_volume"] += 0.03
    else:
        old = np.zeros((8,) * 3, dtype=bool)
        old[7, 3, 1] = True
        core = np.packbits(old)
        row["core_sha256"] = teacher._digest(core)
        teacher.archive(path.with_name("core.npz"), core=core)
    teacher.write(path, dict(row, checksum=teacher._checksum(row)))
    if error == "slope":
        info = angular.write_report(work, scan)
        assert not info["all_slope_checks_passed"]
        assert info["all_fields_passed"]
    elif error == "threshold":
        info = angular.write_report(work, scan)
        assert not info["all_fields_passed"]
        assert info["all_slope_checks_passed"]
    else:
        with pytest.raises(
            ValueError,
            match={
                "mask": "Invalid neutral-core mask",
                "ledger": "Invalid photon inventory",
                "source": "different inputs or kernel",
                "kernel": "different inputs or kernel",
                "settings": "Unexpected case identity",
            }[error],
        ):
            angular.write_report(work, scan)
