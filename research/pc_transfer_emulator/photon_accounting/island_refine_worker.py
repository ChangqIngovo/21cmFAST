"""Repeat the six long-path angular controls with 16² directions per cube face."""

from pathlib import Path

from . import angular_check
from . import final_teacher_check as teacher

DIRECTIONS = 1536
VARIANT = f"path{angular_check.PERIODS}_d{DIRECTIONS}"
CASES = {
    f"seed{seed}_z{z:g}_{slope}_{VARIANT}": (seed, z, slope)
    for seed, z, slope in angular_check.CASES.values()
}
FOCUS_CASE = f"seed107097_z{angular_check.REDSHIFT:g}_rising_{VARIANT}"


def run_case(work: Path, matched: Path, case: str, threads: int) -> None:
    """Advance one 8L field at the finer angular order using archived inputs.

    Parameters
    ----------
    work, matched : Path
        Output campaign and archived native-input directories.
    case : str
        Seed, redshift, slope and quadrature identifier from CASES.
    threads : int
        Number of OpenMP threads used by the characteristic transport.
    """
    teacher._run_settings(
        work,
        matched,
        case,
        threads,
        *CASES[case],
        VARIANT,
        (angular_check.PERIODS, DIRECTIONS, 32),
        folded=True,
    )
