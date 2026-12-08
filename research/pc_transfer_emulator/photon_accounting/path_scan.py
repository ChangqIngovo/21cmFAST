"""Extend the source-centred periodic tracing domain on archived matched coevals."""

from itertools import product
from pathlib import Path

import numpy as np

from . import final_teacher_check as teacher

PERIODS = (1, 2, 3, 4, 6, 8)
ARCHIVED = {1: "production", 2: "path"}
NEW_CASES = {
    f"seed{seed}_z{z:g}_{slope}_path{p}": (seed, z, slope, p)
    for seed, z, slope, p in product(
        teacher.SEEDS, teacher.EPOCHS, teacher.SLOPES, PERIODS[2:]
    )
}


def case_folders(work: Path, base: Path) -> dict[tuple[int, float, str, int], Path]:
    """Map each coeval, slope and tracing length to its original result directory."""
    archived = {
        (seed, z, slope, p): base / f"seed{seed}_z{z:g}_{slope}_{variant}"
        for seed, z, slope in product(teacher.SEEDS, teacher.EPOCHS, teacher.SLOPES)
        for p, variant in ARCHIVED.items()
    }
    return archived | {key: work / name for name, key in NEW_CASES.items()}


def _compare_replay(reference: Path, replay: Path) -> dict:
    old = teacher._read(reference / "result.json")
    new = teacher._read(replay / "result.json")
    keys = (
        "seed",
        "z",
        "slope",
        "settings",
        "arrays",
        "archive_sha256",
        "ic_sha256",
        "target_archive_sha256",
    )
    if any(old["identity"][k] != new["identity"][k] for k in keys):
        raise ValueError(
            f"Replayed and archived coevals used different inputs at {replay}"
        )
    for folder, row in ((reference, old), (replay, new)):
        with np.load(folder / "core.npz", allow_pickle=False) as data:
            if teacher._digest(data["core"]) != row["core_sha256"]:
                raise ValueError(f"Invalid neutral mask at {folder}")
    # This coeval has a finite signal in both slope arms.
    teacher.spectra._same_shells(old["spectra"], new["spectra"])
    k = ("xHI_mass", "xHI_volume", "emitted_per_H", "boundary_per_H", "pending_per_H")
    errors = {name: abs(new[name] - old[name]) for name in k}
    raw, ref = (np.asarray(r["spectra"]["delta2_B"]) for r in (new, old))
    passed = (
        max(errors.values()) <= 1.0e-9
        and old["core_sha256"] == new["core_sha256"]
        and np.allclose(raw, ref, rtol=1.0e-7, atol=1.0e-14)
    )
    report = {
        "passed": bool(passed),
        "archive": str(reference),
        "folded": str(replay),
        "absolute_differences": errors,
        "identical_core": old["core_sha256"] == new["core_sha256"],
        "max_abs_shell_power_difference": float(np.max(np.abs(raw - ref))),
    }
    teacher.write(replay / "tiled_comparison.json", report)
    if not passed:
        raise ValueError(
            f"Folded 2L replay disagrees with archived explicit tiling at {replay}"
        )
    return report


def run_case(work: Path, base: Path, matched: Path, case: str, threads: int) -> None:
    """Run one new length and checkpoint every completed emission dose.

    The two 3L jobs for seed 107031 at z=6.4 first replay 2L on the compact
    solver and verify the archived field mask, power and photon accounting.
    """
    seed, z, slope, p = NEW_CASES[case]
    if p == 3 and (seed, z) == (107031, 6.4):
        replay = f"seed{seed}_z{z:g}_{slope}_replay2"
        teacher._run_settings(
            work,
            matched,
            replay,
            threads,
            seed,
            z,
            slope,
            "replay2",
            (2, 96, 32),
            folded=True,
        )
        _compare_replay(base / f"seed{seed}_z{z:g}_{slope}_path", work / replay)
    teacher._run_settings(
        work,
        matched,
        case,
        threads,
        seed,
        z,
        slope,
        f"path{p}",
        (p, 96, 32),
        folded=True,
    )
