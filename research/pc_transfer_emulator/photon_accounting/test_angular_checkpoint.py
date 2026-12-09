"""Verify the field reconstruction and its association with archived inputs."""

import json
from pathlib import Path

import numpy as np
import pytest

from . import angular_check as angular
from . import angular_checkpoint as reader
from . import final_teacher_check as teacher
from . import path_scan_report


def _pair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> tuple:
    name, case = next(iter(angular.CASES.items()))
    seed, z, slope = case
    work, scan, matched = (
        tmp_path / "refined",
        tmp_path / angular.SCAN_COMMIT,
        tmp_path / "matched",
    )
    folder = matched / "native" / f"fid_{slope}" / f"seed{seed}" / f"z{z:g}"
    capacity = np.arange(1, 65, dtype=np.float64).reshape((4,) * 3)
    source = capacity.astype(np.float32)
    arrays = {"c": teacher._digest(capacity), "s": teacher._digest(source)}
    match = {
        "seed": seed,
        "z": z,
        "scenario": f"fid_{slope}",
        "archive_sha256": "native",
        "initial_density_sha256": "ic",
        "target_archive_sha256": "target",
    }
    teacher.write(folder / "stock_receipt.json", {"array_sha256": arrays})
    monkeypatch.setattr(reader.native, "read_match", lambda _: match)
    monkeypatch.setattr(reader, "_load", lambda *args: {"c": capacity, "s": source})
    monkeypatch.setitem(path_scan_report.GEOMETRY, "dimension", 4)
    expected = []
    for directions, path in (
        (96, angular.baseline_folder(scan, *case)),
        (384, work / name),
    ):
        neutral = np.linspace(0.0, 1.0, 64).reshape((4,) * 3)
        if directions == 384:
            neutral = neutral[::-1]
        ions = capacity * (1.0 - neutral)
        field = 1.0 - ions / capacity
        expected.append(field)
        packed = np.packbits(field > 0.9)
        identity = {
            "seed": seed,
            "z": z,
            "slope": slope,
            "settings": [8, directions, 32],
            "case": path.name,
            "commit": path.parent.name,
            "kernel": "shared kernel",
            "variant": "path8" if directions == 96 else angular.VARIANT,
            "periodic_storage": "fundamental_box",
            "arrays": arrays,
            "archive_sha256": "native",
            "ic_sha256": "ic",
            "target_archive_sha256": "target",
        }
        emitted = float(source.sum(dtype=np.longdouble))
        escaped = float(emitted - ions.sum(dtype=np.longdouble))
        state = {
            "identity": identity,
            "completed": 32,
            "escaped": escaped,
            "pending": 0.0,
            "ions_sha256": teacher._digest(ions),
        }
        row = {
            "identity": identity,
            "strong_neutral_cells": int((field > 0.9).sum()),
            "core_sha256": teacher._digest(packed),
            "mean_B": float((field * capacity).mean()),
            "xHI_mass": float(np.average(field, weights=capacity)),
            "xHI_volume": float(field.mean()),
            "relative_photon_residual": float(
                abs(emitted - ions.sum(dtype=np.longdouble) - escaped) / emitted
            ),
            "pending_per_H": 0.0,
            "boundary_per_H": escaped / emitted,
            "emitted_per_H": 1.0,
        }
        teacher.archive(path / "core.npz", core=packed)
        teacher.write(path / "result.json", dict(row, checksum=teacher._checksum(row)))
        teacher.archive(
            path / "checkpoint.npz",
            ions=ions,
            state=json.dumps(dict(state, checksum=teacher._checksum(state))),
        )
    return (work, scan, matched, name, case), expected


def test_exact_continuous_pair(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reconstruct every grid value for both direction settings."""
    args, expected = _pair(tmp_path, monkeypatch)
    for field, truth in zip(reader.load_pair(*args), expected, strict=True):
        np.testing.assert_array_equal(field, truth)
        assert np.unique(field).size == 64


@pytest.mark.parametrize(
    "corruption", ["dose", "identity", "ions", "mask", "budget", "mean", "inputs"]
)
def test_inconsistent_archives_fail(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, corruption: str
) -> None:
    """Reject each damaged or mismatched case rather than reporting its field."""
    args, _ = _pair(tmp_path, monkeypatch)
    work, _, _, name, _ = args
    folder = work / name
    with np.load(folder / "checkpoint.npz", allow_pickle=False) as data:
        state, ions = json.loads(str(data["state"])), data["ions"]
    state.pop("checksum")
    row = teacher._read(folder / "result.json")
    if corruption == "dose":
        state["completed"] = 31
    elif corruption == "identity":
        state["identity"]["seed"] += 1
    elif corruption == "ions":
        ions[0, 0, 0] = 0.12345
    elif corruption == "mask":
        packed = np.packbits(
            np.roll(1.0 - ions / np.arange(1, 65).reshape(ions.shape) > 0.9, 1)
        )
        teacher.archive(folder / "core.npz", core=packed)
        row["core_sha256"] = teacher._digest(packed)
    elif corruption == "budget":
        state["escaped"] += 1.0
    elif corruption == "mean":
        row["xHI_volume"] += 0.1
    else:
        row["identity"]["target_archive_sha256"] = "unrelated"
        state["identity"] = row["identity"]
    teacher.archive(
        folder / "checkpoint.npz",
        ions=ions,
        state=json.dumps(dict(state, checksum=teacher._checksum(state))),
    )
    teacher.write(folder / "result.json", dict(row, checksum=teacher._checksum(row)))
    with pytest.raises(
        ValueError,
        match={
            "dose": "final dose",
            "identity": "final dose",
            "ions": "final dose",
            "mask": "stored mask",
            "budget": "photon inventory",
            "mean": "averages",
            "inputs": "native archive",
        }[corruption],
    ):
        reader.load_pair(*args)
