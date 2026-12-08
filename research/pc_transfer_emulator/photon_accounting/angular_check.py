"""Measure the response to angular sampling on six fixed long-path coevals."""

from itertools import product
from pathlib import Path

from . import final_teacher_check as teacher
from .path_scan_report import _field_change_5pct, _record, _slope_response

SCAN_COMMIT = "f0d7b7c60f105f5b69eff3837e5d809e14dba3cf"
PERIODS = 8
REDSHIFT = 6.5
VARIANT = "path8_d384"
CASES = {
    f"seed{seed}_z{REDSHIFT:g}_{slope}_{VARIANT}": (seed, REDSHIFT, slope)
    for seed, slope in product(teacher.SEEDS, teacher.SLOPES)
}


def baseline_folder(scan: Path, seed: int, z: float, slope: str) -> Path:
    """Locate the matching completed 8L, 96-direction path-scan case."""
    return scan / f"seed{seed}_z{z:g}_{slope}_path8"


def check_baseline(scan: Path, seed: int, z: float, slope: str) -> dict:
    """Check archive revision, geometry, photon inventory and original neutral mask."""
    folder = baseline_folder(scan, seed, z, slope)
    record = _record((seed, z, slope, PERIODS), folder)
    who = record["identity"]
    if (who["commit"], who["variant"], who.get("periodic_storage")) != (
        SCAN_COMMIT,
        "path8",
        "fundamental_box",
    ):
        raise ValueError(f"Expected the original folded 8L path scan at {folder}")
    return record


def run_case(work: Path, matched: Path, case: str, threads: int) -> None:
    """Solve the matching 384-direction coeval with the original 32 emission doses."""
    seed, z, slope = CASES[case]
    teacher._run_settings(
        work,
        matched,
        case,
        threads,
        seed,
        z,
        slope,
        VARIANT,
        (PERIODS, 384, 32),
        folded=True,
    )


def write_report(work: Path, scan: Path) -> dict:
    """Write the direction comparisons and paired responses under the campaign report lock.

    Parameters
    ----------
    work : Path
        Directory containing the six 384-direction case folders.
    scan : Path
        Archived path scan containing their 96-direction references.

    Returns
    -------
    dict
        Completion count, per-field angular changes and per-seed slope responses.
    """
    missing = [name for name in CASES if not (work / name / "result.json").is_file()]
    summary = {
        "work_directory": str(work.resolve()),
        "reference_directory": str(scan.resolve()),
        "redshift": REDSHIFT,
        "periods": PERIODS,
        "reference_directions": 96,
        "refined_directions": 384,
        "doses": 32,
        "primary_fractional_power_tolerance": 0.05,
        "slope_tolerance_pp": teacher.SLOPE_TOLERANCE_PP,
        "completed": len(CASES) - len(missing),
        "expected": len(CASES),
        "missing": missing,
        "complete": not missing,
    }
    if not missing:
        fields, slopes, records = [], [], {}
        for name, (seed, z, slope) in CASES.items():
            base = check_baseline(scan, seed, z, slope)
            refined = _record((seed, z, slope, PERIODS), work / name, directions=384)
            b, r = base["identity"], refined["identity"]
            same = (
                "arrays",
                "archive_sha256",
                "ic_sha256",
                "target_archive_sha256",
                "kernel",
                "periodic_storage",
            )
            if (
                r["variant"] != VARIANT
                or any(b[k] != r[k] for k in same)
                or base["emitted_per_H"] != refined["emitted_per_H"]
            ):
                raise ValueError(
                    f"Angular comparison used different inputs or kernel at {name}"
                )
            changes = _field_change_5pct(
                work,
                base,
                refined,
                (baseline_folder(scan, seed, z, slope), work / name),
            )
            records[seed, slope, 96] = base
            records[seed, slope, 384] = refined
            fields.append(
                {
                    "seed": seed,
                    "slope": slope,
                    **changes,
                    "strong_neutral_cells_96": base["strong_neutral_cells"],
                    "strong_neutral_cells_384": refined["strong_neutral_cells"],
                    "volume_change_pp": 100
                    * (refined["xHI_volume"] - base["xHI_volume"]),
                    "mass_change_pp": 100 * (refined["xHI_mass"] - base["xHI_mass"]),
                    "boundary_per_H_change": refined["boundary_per_H"]
                    - base["boundary_per_H"],
                }
            )

        for seed in teacher.SEEDS:
            responses = [
                _slope_response(
                    seed,
                    REDSHIFT,
                    PERIODS,
                    *(records[seed, slope, d] for slope in teacher.SLOPES),
                )
                for d in (96, 384)
            ]
            volume = [v["rising_minus_falling_volume_pp"] for v in responses]
            mass = [v["rising_minus_falling_mass_pp"] for v in responses]
            slopes.append(
                {
                    "seed": seed,
                    "volume_response_96_pp": volume[0],
                    "volume_response_384_pp": volume[1],
                    "mass_response_96_pp": mass[0],
                    "mass_response_384_pp": mass[1],
                    "volume_response_change_pp": volume[1] - volume[0],
                    "mass_response_change_pp": mass[1] - mass[0],
                    "volume_sign_96": responses[0]["volume_sign"],
                    "volume_sign_384": responses[1]["volume_sign"],
                    "volume_slope_pass": abs(volume[1] - volume[0])
                    <= teacher.SLOPE_TOLERANCE_PP,
                }
            )
        passed_fields = all(r["field_pass"] for r in fields)
        passed_slopes = all(r["volume_slope_pass"] for r in slopes)
        summary.update(
            fields=fields,
            slopes=slopes,
            all_fields_passed=passed_fields,
            all_slope_checks_passed=passed_slopes,
            all_checks_passed=passed_fields and passed_slopes,
            max_relative_photon_residual=max(
                r["relative_photon_residual"] for r in records.values()
            ),
        )
    teacher.write(work / "summary.json", summary)
    return summary
