"""Exercise morphology reporting against the same packed archives as the angular check."""

import json
from pathlib import Path

import numpy as np
import pytest

from . import angular_check as angular
from . import angular_morphology as morphology
from . import final_teacher_check as teacher
from . import path_scan_report as path_report
from .test_angular_check import _cases


def test_archive_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Resolve both directions, three seeds and two slopes from archived receipts."""
    work, scan = _cases(tmp_path, monkeypatch)
    monkeypatch.setitem(path_report.GEOMETRY, "box_len", 16.0)
    case = next(iter(angular.CASES))
    seed, _, slope = angular.CASES[case]
    folder = work / case
    core = np.zeros((8, 8, 8), dtype=bool)
    core[1, 2, 4] = core[5, 6, 7] = True
    packed = np.packbits(core)
    receipt = teacher._read(folder / "result.json")
    receipt.update(core_sha256=teacher._digest(packed), strong_neutral_cells=2)
    teacher.archive(folder / "core.npz", core=packed)
    teacher.write(
        folder / "result.json", dict(receipt, checksum=teacher._checksum(receipt))
    )
    angular.write_report(work, scan)
    original = (work / "summary.json").read_bytes()
    morphology.report_morphology(work)
    assert (work / "summary.json").read_bytes() == original
    result = json.loads((work / "angular_morphology.json").read_text())
    assert result["cell_size_cMpc"] == 2.0
    assert len(result["fields"]) == 6
    first = next(
        row for row in result["fields"] if (row["seed"], row["slope"]) == (seed, slope)
    )
    gained, lost = first["only_384"], first["only_96"]
    assert (
        gained["changed_cells"],
        gained["within_one_cell"],
        gained["distant_islands"],
    ) == (2, 1, 1)
    assert (
        lost["changed_cells"],
        lost["within_one_cell"],
        lost["distant_islands"],
    ) == (1, 1, 0)
    assert first["within_one_fraction"] == pytest.approx(2 / 3)
    data = json.loads(original)
    data["fields"][0]["core_fp"] += 1
    teacher.write(work / "summary.json", data)
    with pytest.raises(ValueError, match="overlap"):
        morphology.report_morphology(work)
    teacher.write(work / "summary.json", json.loads(original))
    teacher.archive(folder / "core.npz", core=np.zeros_like(packed))
    with pytest.raises(ValueError, match="mask"):
        morphology.report_morphology(work)


def test_incomplete_archive(tmp_path: Path) -> None:
    """The report requires the six completed pairs."""
    teacher.write(tmp_path / "summary.json", {"complete": False})
    with pytest.raises(ValueError, match="complete"):
        morphology.report_morphology(tmp_path)
