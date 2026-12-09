"""Exercise the six-pair continuous neutral-field report and its output maps."""

import json
from pathlib import Path

import numpy as np
import pytest

from . import angular_xhi_report as report
from .angular_check import CASES, SCAN_COMMIT
from .final_teacher_check import write


def test_six_pair_maps_and_consistency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Keep changes below the mask threshold and publish only fully checked reports."""
    work, scan = tmp_path / "angular", tmp_path / SCAN_COMMIT
    write(
        work / "campaign.json",
        {
            "commit": work.name,
            "scan_commit": SCAN_COMMIT,
            "scan": str(scan),
            "matched": str(tmp_path / "matched"),
        },
    )
    a = np.zeros((8,) * 3)
    b = a.copy()
    a[0, 0, 0] = 0.99
    b[5, 4, 3] = 1.0
    a[4, 4, 4] = b[4, 4, 4] = 0.95
    b[3, 5, 7] = 0.125
    rows = [
        {
            "seed": seed,
            "slope": slope,
            "core_tp": 1,
            "core_fp": 1,
            "core_fn": 1,
            "volume_change_pp": 100 * (b.mean() - a.mean()),
        }
        for seed, _, slope in CASES.values()
    ]
    angular = {"complete": True, "reference_directory": str(scan), "fields": rows}
    write(work / "summary.json", angular)
    monkeypatch.setattr(report, "load_pair", lambda *args: (a, b))
    report.report_xhi(work)
    output = work / "angular_xhi"
    original = (output / "summary.json").read_bytes()
    info = json.loads(original)
    assert len(info["fields"]) == 6
    assert len(list(output.glob("*.npz"))) == 6
    assert info["total_compared_cells"] == 6 * a.size
    assert info["total_unequal_cells"] == 6 * 3
    for field in info["fields"]:
        with np.load(output / field["map_file"], allow_pickle=False) as maps:
            np.testing.assert_array_equal(maps["xHI_96"], a)
            np.testing.assert_array_equal(maps["xHI_384"], b)
            np.testing.assert_array_equal(maps["delta_xHI"], b - a)
        assert field["regions"]["neither"]["unequal_cells"] == 1
    focus = json.loads((output / "island_107097_rising.json").read_text())
    assert focus["member_count"] == 1
    assert focus["anchor_ijk"] == [0, 0, 0]
    rows[-1]["core_fp"] = 0
    write(work / "summary.json", angular)
    with pytest.raises(ValueError, match="archived angular"):
        report.report_xhi(work)
    assert (output / "summary.json").read_bytes() == original


def test_incomplete_archive(tmp_path: Path) -> None:
    """An incomplete campaign has no published xHI diagnostic."""
    write(tmp_path / "summary.json", {"complete": False})
    with pytest.raises(ValueError, match="complete"):
        report.report_xhi(tmp_path)
    assert not (tmp_path / "angular_xhi").exists()
