"""Inspect continuous differences in all six completed 8L angular checkpoint pairs."""

import fcntl
import json
import math
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .angular_check import CASES, PERIODS, REDSHIFT, SCAN_COMMIT
from .angular_checkpoint import load_pair
from .angular_xhi_islands import focus_island
from .angular_xhi_metrics import compare_fields
from .final_teacher_check import write
from .path_scan_report import GEOMETRY


def report_xhi(work: Path) -> None:
    """Write lossless paired maps, regional statistics and the selected island catalogue.

    Parameters
    ----------
    work : Path
        Completed angular campaign directory, including the manifest that locates
        its 96-direction reference and the matching native hydrogen capacities.
    """
    work = work.resolve()
    angular = json.loads((work / "summary.json").read_text())
    if not angular["complete"]:
        raise ValueError(f"Expected a complete angular run at {work}")
    manifest = json.loads((work / "campaign.json").read_text())
    scan, matched = (
        Path(manifest["scan"]).resolve(),
        Path(manifest["matched"]).resolve(),
    )
    fields = {(r["seed"], r["slope"]): r for r in angular["fields"]}
    if (
        manifest["commit"] != work.name
        or manifest["scan_commit"] != SCAN_COMMIT
        or scan.name != SCAN_COMMIT
        or scan != Path(angular["reference_directory"]).resolve()
        or len(angular["fields"]) != len(CASES)
        or fields.keys() != {(seed, slope) for seed, _, slope in CASES.values()}
    ):
        raise ValueError(f"Expected six matched 96/384-direction pairs at {work}")

    out = work / "angular_xhi"
    island_file = "island_107097_rising.json"
    results = []
    cell_size = GEOMETRY["box_len"] / GEOMETRY["dimension"]
    with TemporaryDirectory(dir=work, prefix=".angular_xhi-") as temp:
        stage = Path(temp)
        for name, case in CASES.items():
            seed, _, slope = case
            x96, x384 = load_pair(work, scan, matched, name, case)
            scores = compare_fields(x96, x384)
            regions = scores["regions"]
            full = regions["all"]
            old = fields[seed, slope]
            reconstructed_counts = (
                regions["both"]["cells"],
                regions["only_96"]["cells"],
                regions["only_384"]["cells"],
            )
            if reconstructed_counts != (
                old["core_tp"],
                old["core_fn"],
                old["core_fp"],
            ) or not math.isclose(
                100 * full["bias_384_minus_96"],
                old["volume_change_pp"],
                rel_tol=1e-10,
                abs_tol=1e-11,
            ):
                raise ValueError(
                    f"Continuous fields differ from the archived angular summary at {name}"
                )
            map_file = f"seed{seed}_{slope}.npz"
            delta = x384 - x96
            peak = np.unravel_index(np.argmax(np.abs(delta)), delta.shape)
            np.savez_compressed(
                stage / map_file, xHI_96=x96, xHI_384=x384, delta_xHI=delta
            )
            results.append(
                {
                    "seed": seed,
                    "slope": slope,
                    "map_file": map_file,
                    **scores,
                    "peak_abs_delta_cell": {
                        "ijk": [int(j) for j in peak],
                        "xHI_96": float(x96[peak]),
                        "xHI_384": float(x384[peak]),
                        "delta_xHI": float(delta[peak]),
                    },
                }
            )
            if (seed, slope) == (107097, "rising"):
                island = focus_island(x96, x384)
                write(
                    stage / island_file,
                    {
                        "seed": seed,
                        "slope": slope,
                        "redshift": REDSHIFT,
                        "cell_size_cMpc": cell_size,
                        "threshold": 0.9,
                        "selection": "Largest periodic face-connected 96-direction island entirely farther than one grid spacing from the 384-direction mask",
                        **island,
                    },
                )
            sys.stdout.write(
                f"{seed} {slope:7}  MAE={full['mean_abs_delta']:.6g}  "
                f"max|delta|={full['abs_delta_max']:.6g}  "
                f"96-only={regions['only_96']['cells']}  384-only={regions['only_384']['cells']}\n"
            )
            sys.stdout.flush()

        summary = {
            "work_directory": str(work),
            "reference_directory": str(scan),
            "matched_directory": str(matched),
            "redshift": REDSHIFT,
            "periods": PERIODS,
            "directions": [96, 384],
            "doses": 32,
            "threshold": 0.9,
            "cell_size_cMpc": cell_size,
            "delta_definition": "xHI_384 minus xHI_96 (neutral fraction)",
            "total_compared_cells": sum(r["regions"]["all"]["cells"] for r in results),
            "total_unequal_cells": sum(
                r["regions"]["all"]["unequal_cells"] for r in results
            ),
            "focus_island_file": island_file,
            "fields": results,
        }
        write(stage / "summary.json", summary)
        with (work / "report.lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            if out.exists():
                for filename in [
                    *(r["map_file"] for r in results),
                    island_file,
                    "summary.json",
                ]:
                    (stage / filename).replace(out / filename)
            else:
                stage.rename(out)
    sys.stdout.write(
        f"107097 rising: selected 96-only island, {island['member_count']} cells\n"
    )
    for name in ("island", "shell"):
        if island[name] is not None and island[name]["stats"]["cells"]:
            stats = island[name]["stats"]
            sys.stdout.write(
                f"  {name} mean xHI: {stats['x96']['mean']:.6f} (96) -> "
                f"{stats['x384']['mean']:.6f} (384), "
                f"median |delta|={stats['abs_delta_p50']:.6f}\n"
            )
    sys.stdout.write(f"{out / 'summary.json'}\n{out / island_file}\n")
