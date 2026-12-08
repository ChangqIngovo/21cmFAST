"""Check the path scan against the original explicit periodic tiling."""

from pathlib import Path

import numpy as np
import pytest

from . import final_teacher_check as teacher
from . import path_scan as scan


def test_layout_reuses_only_the_two_archived_lengths(tmp_path: Path) -> None:
    """The new four lengths must create 48 unique jobs."""
    work, base = tmp_path / "new", tmp_path / "old"
    folders = scan.case_folders(work, base)
    assert len(folders) == 72
    assert len(scan.NEW_CASES) == 48
    for (seed, z, slope, periods), folder in folders.items():
        if periods <= 2:
            assert folder.parent == base
            assert teacher.CASES[folder.name][:3] == (seed, z, slope)
            assert teacher.SETTINGS[teacher.CASES[folder.name][3]] == (periods, 96, 32)
        else:
            assert folder.parent == work
            assert scan.NEW_CASES[folder.name] == (seed, z, slope, periods)


@pytest.mark.parametrize("periods", [2, 3, 4])
def test_folded_multi_dose_matches_tiling(tmp_path: Path, periods: int) -> None:
    """Check the ionized grid and boundary ledger after four emission doses."""
    rng = np.random.default_rng(29)
    c = rng.uniform(0.3, 1.9, size=(4,) * 3)
    s = np.zeros_like(c)
    s[1, 2, 3] = 0.99 * c.sum()
    settings = (periods, 24, 4)
    fields, records = [], []
    for folded in (False, True):
        folder = tmp_path / str(folded)
        folder.mkdir()
        field, record = teacher._solve_doses(
            s, c, 6.4, 256.0, settings, 2, folder, {"folded": folded}, folded=folded
        )
        fields.append(field)
        records.append(record)
    np.testing.assert_allclose(*fields, rtol=0.0, atol=1.0e-12)
    assert records[1] == pytest.approx(records[0], abs=1.0e-12, rel=0.0)


def test_gadi_replay_detects_a_shifted_core(tmp_path: Path) -> None:
    """A translated neutral core can have unchanged means and power."""
    ref, replay = tmp_path / "tiled", tmp_path / "folded"
    field = np.zeros((8,) * 3)
    field[1, 1, 1] = 1
    shifted = np.roll(field, 2, axis=0)
    for folder, xhi in ((ref, field), (replay, field), (replay, shifted)):
        core = np.packbits(xhi > 0.9)
        teacher.archive(folder / "core.npz", core=core)
        identity = {
            "seed": 107031,
            "z": 6.4,
            "slope": "rising",
            "settings": [2, 96, 32],
            "arrays": {"s": "source", "c": "density"},
            "archive_sha256": "native",
            "ic_sha256": "ic",
            "target_archive_sha256": "target",
        }
        record = {
            "identity": identity,
            "core_sha256": teacher._digest(core),
            "spectra": teacher.spectra.spectra(xhi, np.ones_like(xhi)),
            "xHI_volume": float(xhi.mean()),
            "xHI_mass": float(xhi.mean()),
            "emitted_per_H": 1.0,
            "boundary_per_H": float(xhi.mean()),
            "pending_per_H": 0.0,
        }
        teacher.write(
            folder / "result.json", dict(record, checksum=teacher._checksum(record))
        )
        if folder == replay and xhi is field:
            assert scan._compare_replay(ref, replay)["passed"]
    with pytest.raises(ValueError, match="disagrees"):
        scan._compare_replay(ref, replay)
