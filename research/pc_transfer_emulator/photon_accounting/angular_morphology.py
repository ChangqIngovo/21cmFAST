"""Locate spatial differences between the archived 96- and 384-direction neutral masks."""

import json
import sys
from pathlib import Path

import numpy as np

from . import path_scan_report as path_report
from .angular_check import CASES, PERIODS, REDSHIFT, SCAN_COMMIT, baseline_folder
from .angular_mask_geometry import compare_direction
from .final_teacher_check import _read, write


def _mask(folder: Path, directions: int, case: tuple[int, float, str]) -> np.ndarray:
    row = _read(folder / "result.json")
    who = row["identity"]
    if (
        (who["seed"], who["z"], who["slope"]) != case
        or (who["case"], who["commit"]) != (folder.name, folder.parent.name)
        or who["settings"] != [PERIODS, directions, 32]
    ):
        raise ValueError(f"Unexpected angular mask identity at {folder}")
    packed = path_report._packed_core(folder, row)
    n = path_report.GEOMETRY["dimension"]
    return np.unpackbits(packed, count=n**3).reshape((n,) * 3).astype(bool)


def report_morphology(work: Path) -> None:
    """Compare archived strong-neutral islands in both directions and save the results.

    Parameters
    ----------
    work : Path
        Completed angular campaign with its original summary and six 384-direction
        masks. The summary identifies the six corresponding 96-direction masks.
    """
    summary = json.loads((work / "summary.json").read_text())
    if not summary["complete"]:
        raise ValueError(f"Angular run must be complete: {work}")
    scan = Path(summary["reference_directory"])
    fields = {(row["seed"], row["slope"]): row for row in summary["fields"]}
    if (
        scan.name != SCAN_COMMIT
        or len(summary["fields"]) != len(CASES)
        or fields.keys() != {(seed, slope) for seed, _, slope in CASES.values()}
    ):
        raise ValueError(
            f"Expected six angular pairs from the archived path scan at {work}"
        )

    rows = []
    lines = [
        "seed    slope   changed  within_1_grid  distant_islands_96_only  distant_islands_384_only"
    ]
    for name, case in CASES.items():
        seed, _, slope = case
        base = _mask(baseline_folder(scan, *case), 96, case)
        refined = _mask(work / name, 384, case)
        lost = compare_direction(base, refined)
        gained = compare_direction(refined, base)
        field = fields[seed, slope]
        overlap = int(np.count_nonzero(base & refined))
        if (overlap, lost["changed_cells"], gained["changed_cells"]) != (
            field["core_tp"],
            field["core_fn"],
            field["core_fp"],
        ):
            raise ValueError(
                f"Mask overlap differs from the archived summary for {name}"
            )
        changed = lost["changed_cells"] + gained["changed_cells"]
        near = lost["within_one_cell"] + gained["within_one_cell"]
        fraction = near / changed if changed else None
        rows.append(
            {
                "seed": seed,
                "slope": slope,
                "shared_cells": overlap,
                "changed_cells": changed,
                "within_one_fraction": fraction,
                "only_96": lost,
                "only_384": gained,
            }
        )
        percent = f"{fraction:.1%}" if fraction is not None else "n/a"
        lines.append(
            f"{seed}  {slope:7} {changed:7}  {percent:>13}  "
            f"{lost['distant_islands']:>22}  {gained['distant_islands']:>23}"
        )

    geometry = path_report.GEOMETRY
    output = work / "angular_morphology.json"
    write(
        output,
        {
            "reference_directory": str(scan),
            "work_directory": str(work.resolve()),
            "redshift": REDSHIFT,
            "periods": PERIODS,
            "reference_directions": 96,
            "refined_directions": 384,
            "xHI_threshold": 0.9,
            "dimension": geometry["dimension"],
            "cell_size_cMpc": geometry["box_len"] / geometry["dimension"],
            "island_connectivity": 6,
            "periodic": True,
            "distance_units": "grid spacings (cell centres)",
            "fields": rows,
        },
    )
    sys.stdout.write("\n".join([*lines, str(output)]) + "\n")
