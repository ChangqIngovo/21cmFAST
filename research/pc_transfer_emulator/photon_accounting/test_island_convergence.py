"""Verify continuous angular refinement at fixed historical island coordinates."""

import json
from pathlib import Path

import numpy as np
import pytest

from . import (
    angular_checkpoint,
    final_teacher_check,
    island_convergence,
    path_scan_report,
)
from .angular_check import SCAN_COMMIT, baseline_folder
from .angular_xhi_islands import focus_island
from .island_refine_worker import CASES, DIRECTIONS, FOCUS_CASE


def _archive(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple:
    work, angular = tmp_path / "high", tmp_path / "middle"
    matched, scan = tmp_path / "native-inputs", tmp_path / SCAN_COMMIT
    work.mkdir()
    final_teacher_check.write(
        angular / "campaign.json",
        {
            "commit": angular.name,
            "scan": str(scan),
            "scan_commit": scan.name,
            "matched": str(matched),
        },
    )
    monkeypatch.setitem(path_scan_report.GEOMETRY, "dimension", 8)
    capacity = np.ones((8,) * 3)
    source = np.ones_like(capacity)
    arrays = {"c": capacity, "s": source}
    hashes = {k: final_teacher_check._digest(v) for k, v in arrays.items()}
    monkeypatch.setattr(angular_checkpoint, "_load", lambda *_: arrays)
    monkeypatch.setattr(
        angular_checkpoint.native,
        "read_match",
        lambda folder: {
            "archive_sha256": "src",
            "target_archive_sha256": "target",
            "initial_density_sha256": "ic",
            "seed": 107097,
            "z": 6.5,
            "scenario": folder.parent.parent.name,
        },
    )
    selected = [name for name, case in CASES.items() if case[0] == 107097]
    for name in selected:
        case = CASES[name]
        seed, z, slope = case
        native = matched / "native" / f"fid_{slope}" / f"seed{seed}" / f"z{z:g}"
        final_teacher_check.write(
            native / "stock_receipt.json", {"array_sha256": hashes}
        )
        coarse = baseline_folder(scan, *case)
        for d, folder in [
            (96, coarse),
            (384, angular / f"{coarse.name}_d384"),
            (DIRECTIONS, work / name),
        ]:
            x = np.zeros(capacity.shape)
            x[4, 4, 4] = 1
            if slope == "rising":
                x[0, 0, 0] = {96: 1.0, 384: 0.25, DIRECTIONS: 0.375}[d]
                if d == DIRECTIONS:
                    x[2, 0, 3] = 1.0
            ions = capacity * (1.0 - x)
            mask = np.packbits(x > 0.9)
            ident = {
                "case": folder.name,
                "commit": folder.parent.name,
                "seed": seed,
                "z": z,
                "slope": slope,
                "settings": [8, d, 32],
                "variant": "path8" if d == 96 else f"path8_d{d}",
                "arrays": hashes,
                "archive_sha256": "src",
                "ic_sha256": "ic",
                "target_archive_sha256": "target",
                "kernel": "k",
                "periodic_storage": "fundamental_box",
            }
            row = {
                "identity": ident,
                "xHI_volume": float(x.mean()),
                "xHI_mass": float(x.mean()),
                "mean_B": float(x.mean()),
                "emitted_per_H": 1.0,
                "boundary_per_H": float(x.mean()),
                "pending_per_H": 0.0,
                "relative_photon_residual": 0.0,
                "strong_neutral_cells": int((x > 0.9).sum()),
                "core_sha256": final_teacher_check._digest(mask),
                "spectra": final_teacher_check.spectra.spectra(x, capacity),
            }
            state = {
                "identity": ident,
                "ions_sha256": final_teacher_check._digest(ions),
                "completed": 32,
                "escaped": float(x.sum()),
                "pending": 0.0,
            }
            final_teacher_check.write(
                folder / "result.json",
                dict(row, checksum=final_teacher_check._checksum(row)),
            )
            final_teacher_check.archive(folder / "core.npz", core=mask)
            final_teacher_check.archive(
                folder / "checkpoint.npz",
                ions=ions,
                state=json.dumps(
                    dict(state, checksum=final_teacher_check._checksum(state))
                ),
            )
    return work, angular, selected


def test_tracks_original_coordinates_and_both_slopes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Later neutral features cannot change the original periodic island or shell."""
    work, angular, selected = _archive(tmp_path, monkeypatch)
    fields, _, _ = island_convergence.load_case_fields(work, angular, FOCUS_CASE)
    prior = focus_island(fields[96], fields[384])
    saved = angular / "angular_xhi" / "island_107097_rising.json"
    final_teacher_check.write(saved, {"seed": 107097, "slope": "rising", **prior})
    summary = island_convergence.write_convergence(work, angular, selected)
    assert summary["complete"]
    assert len(summary["fields"]) == 2
    assert len(summary["slopes"]) == 1
    assert summary["max_relative_photon_residual"] == 0.0
    cohort = summary["focus"]
    assert cohort["archived_coordinates_verified"]
    assert cohort["island"]["cells"] == [
        {"ijk": [0, 0, 0], "xHI_96": 1.0, "xHI_384": 0.25, f"xHI_{DIRECTIONS}": 0.375}
    ]
    assert len(cohort["shell"]["cells"]) == 6
    assert [7, 0, 0] in [r["ijk"] for r in cohort["shell"]["cells"]]
    assert cohort["island"]["mae_change_ratio"] == pytest.approx(0.125 / 0.75)
    assert cohort["shell"]["mae_change_ratio"] is None
    assert (work / "convergence.json").is_file()
    prior["shell"]["cells"][0]["ijk"] = [1, 1, 1]
    final_teacher_check.write(saved, {"seed": 107097, "slope": "rising", **prior})
    with pytest.raises(ValueError, match="coordinates"):
        island_convergence.write_convergence(work, angular, selected)


def test_partial_and_changed_input(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Report finished fields and reject a changed transport kernel."""
    work, angular, selected = _archive(tmp_path, monkeypatch)
    other = next(name for name in CASES if name not in selected)
    report = island_convergence.write_convergence(work, angular, [FOCUS_CASE, other])
    assert not report["complete"]
    assert report["completed"] == 1
    assert report["missing"] == [other]
    assert report["slopes"] == []
    assert not report["focus"]["archived_coordinates_verified"]
    record_path = work / FOCUS_CASE / "result.json"
    row = final_teacher_check._read(record_path)
    row["identity"]["kernel"] = "different"
    final_teacher_check.write(
        record_path, dict(row, checksum=final_teacher_check._checksum(row))
    )
    with pytest.raises(ValueError, match="controls"):
        island_convergence.load_case_fields(work, angular, FOCUS_CASE)
