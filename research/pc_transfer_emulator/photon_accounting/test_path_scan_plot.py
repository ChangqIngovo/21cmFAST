"""Exercise the path-scan PDF with and without the archived binary masks."""

import csv
from pathlib import Path

import numpy as np
import pytest

pytest.importorskip("matplotlib")

from .path_scan_plot import _plot


def _table(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def test_path_scan_pdf(tmp_path: Path) -> None:
    """Render paired trends and co-registered slices, retaining undefined IoU."""
    response, counts, changes = [], [], []
    for seed in (3, 11, 29):
        for z in (6.4, 6.5):
            for periods in (1, 2, 4):
                case = {"seed": seed, "redshift": z, "periods": periods}
                response.append(dict(case, rising_minus_falling_volume_pp=1 / periods))
                for slope in ("falling", "rising"):
                    folder = tmp_path / f"{seed}_{z}_{slope}_{periods}"
                    folder.mkdir()
                    mask = np.zeros((8, 8, 8), dtype=bool)
                    if z == 6.4:
                        mask[4, :2, :periods] = True
                    np.savez(folder / "core.npz", core=np.packbits(mask))
                    counts.append(
                        dict(
                            case,
                            slope=slope,
                            strong_neutral_cells=mask.sum(),
                            folder=str(folder),
                        )
                    )
                    if periods > 1:
                        changes.append(
                            {
                                "seed": seed,
                                "redshift": z,
                                "from_periods": periods // 2,
                                "to_periods": periods,
                                "slope": slope,
                                "core_iou": "" if z == 6.5 else 0.5,
                            }
                        )
    _table(tmp_path / "slope_response.csv", response)
    _table(tmp_path / "neutral_structure.csv", counts)
    _table(tmp_path / "path_comparisons.csv", changes)
    overview = tmp_path / "overview.pdf"
    with_slices = tmp_path / "slices.pdf"
    _plot(tmp_path, overview, slices=False)
    _plot(tmp_path, with_slices, slices=True)
    assert overview.read_bytes().startswith(b"%PDF-")
    assert with_slices.stat().st_size > overview.stat().st_size
