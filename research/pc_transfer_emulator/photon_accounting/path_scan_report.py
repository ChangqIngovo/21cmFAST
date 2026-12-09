"""Compare the same matched source fields across lengths of the transport boundary."""

import math
from itertools import combinations, product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from research.pc_transfer_emulator.budget_match.native import BUDGET_RTOL
from research.pc_transfer_emulator.budget_match.report import _write_csv
from research.pc_transfer_emulator.fesc_validation.native import GEOMETRY
from research.pc_transfer_emulator.validated.run import write

from .final_teacher_check import (
    EPOCHS,
    SEEDS,
    SLOPE_TOLERANCE_PP,
    SLOPES,
    _digest,
    _field_change,
    _read,
)

LEDGER_TOL = 2.0e-10  # Same independent final ledger threshold as _solve_doses.
OBSERVABLES = (
    "xHI_volume",
    "xHI_mass",
    "strong_neutral_cells",
    "mean_B",
    "emitted_per_H",
    "boundary_per_H",
    "pending_per_H",
    "relative_photon_residual",
)


def _record(
    key: tuple[int, float, str, int], folder: Path, *, directions: int = 96
) -> dict:
    seed, z, slope, periods = key
    row = _read(folder / "result.json")
    who = row["identity"]
    if (who["seed"], who["z"], who["slope"], who["case"], who["commit"]) != (
        seed,
        z,
        slope,
        folder.name,
        folder.parent.name,
    ) or who["settings"] != [periods, directions, 32]:
        raise ValueError(f"Unexpected case identity or transport settings at {folder}")
    emitted, boundary, pending = [
        row[k] for k in ("emitted_per_H", "boundary_per_H", "pending_per_H")
    ]
    net_absorbed = 1.0 - row["xHI_mass"]
    if (
        not all(math.isfinite(row[k]) for k in OBSERVABLES)
        or min(emitted, boundary, pending) < 0
        or not 0 <= row["relative_photon_residual"] <= LEDGER_TOL
        or abs(emitted - net_absorbed - boundary - pending)
        > LEDGER_TOL * emitted + 1e-14
    ):
        raise ValueError(f"Invalid photon inventory at {folder}")
    _packed_core(folder, row)
    return row


def _packed_core(folder: Path, row: dict) -> np.ndarray:
    """Read the packed strong-neutral mask and verify its receipt."""
    with np.load(folder / "core.npz", allow_pickle=False) as data:
        mask = data["core"]
    cells = GEOMETRY["dimension"] ** 3
    if (
        mask.shape != ((cells + 7) // 8,)
        or mask.dtype != np.uint8
        or _digest(mask) != row["core_sha256"]
        or int(np.unpackbits(mask).sum()) != row["strong_neutral_cells"]
    ):
        raise ValueError(f"Invalid neutral-core mask or cell count at {folder}")
    return mask


def _sign(value: float) -> str:
    if value >= SLOPE_TOLERANCE_PP:
        return "positive"
    if value <= -SLOPE_TOLERANCE_PP:
        return "negative"
    return "unresolved"


def _slope_response(
    seed: int, z: float, periods: int, falling: dict, rising: dict
) -> dict:
    a, b = falling["identity"], rising["identity"]
    if (
        a["arrays"]["c"] != b["arrays"]["c"]
        or a["ic_sha256"] != b["ic_sha256"]
        or a["target_archive_sha256"] != b["target_archive_sha256"]
        or a["kernel"] != b["kernel"]
        or not math.isclose(
            falling["emitted_per_H"], rising["emitted_per_H"], rel_tol=BUDGET_RTOL
        )
    ):
        raise ValueError(
            f"Unmatched rising/falling inputs at seed={seed}, z={z}, periods={periods}"
        )
    volume = 100.0 * (rising["xHI_volume"] - falling["xHI_volume"])
    mass = 100.0 * (rising["xHI_mass"] - falling["xHI_mass"])
    return {
        "seed": seed,
        "redshift": z,
        "periods": periods,
        "rising_minus_falling_volume_pp": volume,
        "rising_minus_falling_mass_pp": mass,
        "volume_sign": _sign(volume),
        "mass_sign": _sign(mass),
    }


def _field_change_5pct(
    work: Path, base: dict, refined: dict, folders: tuple[Path, Path]
) -> dict:
    scores = _field_change(work, base, refined, folders=folders)
    # The historical teacher report also records a stricter 1% diagnostic.
    scores["field_pass"] = (
        scores["core_pass"]
        and scores["endpoint_pass"]
        and scores["both_primary_power_pass_5pct"] is not False
    )
    union = scores["core_tp"] + scores["core_fn"] + scores["core_fp"]
    return {"core_iou": scores["core_tp"] / union if union else None, **scores}


def write_report(
    work: Path,
    periods: tuple[int, ...],
    folders: dict[tuple[int, float, str, int], Path],
) -> dict:
    """Report all expected seed/epoch/slope cases. The caller serializes concurrent writers."""
    work = Path(work)
    periods = tuple(periods)
    if len(periods) < 3 or tuple(sorted(set(periods))) != periods or periods[0] < 1:
        raise ValueError(
            "At least three distinct, increasing positive period counts are required"
        )
    expected = list(product(SEEDS, EPOCHS, SLOPES, periods))
    if set(expected) != set(folders):
        raise ValueError("Case folders do not cover the path scan exactly once")
    records, neutral, missing = {}, [], []
    for key in expected:
        folder = Path(folders[key])
        if not (folder / "result.json").is_file():
            missing.append(
                {"seed": key[0], "redshift": key[1], "slope": key[2], "periods": key[3]}
            )
            continue
        row = _record(key, folder)
        records[key] = row
        neutral.append(
            dict(
                seed=key[0],
                redshift=key[1],
                slope=key[2],
                periods=key[3],
                folder=str(folder.resolve()),
                core_fraction=row["strong_neutral_cells"] / GEOMETRY["dimension"] ** 3,
                **{k: row[k] for k in OBSERVABLES},
            )
        )
    info = {
        "work_directory": str(work.resolve()),
        "complete": not missing,
        "expected": len(expected),
        "completed": len(records),
        "periods": list(periods),
        "missing": missing,
    }
    if missing:
        write(work / "summary.json", info)
        return info

    slopes, comparisons, terminal = [], [], []
    tail = periods[-3:]
    for seed, z in product(SEEDS, EPOCHS):
        responses = {}
        for p in periods:
            falling, rising = (records[seed, z, slope, p] for slope in SLOPES)
            responses[p] = _slope_response(seed, z, p, falling, rising)
            slopes.append(responses[p])
        tail_fields, tail_shifts = [], []
        for a, b in combinations(periods, 2):
            dv = (
                responses[b]["rising_minus_falling_volume_pp"]
                - responses[a]["rising_minus_falling_volume_pp"]
            )
            dm = (
                responses[b]["rising_minus_falling_mass_pp"]
                - responses[a]["rising_minus_falling_mass_pp"]
            )
            is_tail = a in tail and b in tail
            if is_tail:
                tail_shifts.append(abs(dv))
            for slope in SLOPES:
                key_a, key_b = (seed, z, slope, a), (seed, z, slope, b)
                base, longer = records[key_a], records[key_b]
                id_a, id_b = base["identity"], longer["identity"]
                if any(
                    id_a[k] != id_b[k]
                    for k in (
                        "arrays",
                        "archive_sha256",
                        "target_archive_sha256",
                        "ic_sha256",
                    )
                ):
                    raise ValueError(
                        f"Path lengths have different input fields at {key_a}, {key_b}"
                    )
                if (
                    id_a["commit"] == id_b["commit"]
                    and id_a["kernel"] != id_b["kernel"]
                ) or base["emitted_per_H"] != longer["emitted_per_H"]:
                    raise ValueError(
                        f"Path lengths have different kernels within a revision or emission at {key_a}, {key_b}"
                    )
                scores = _field_change_5pct(
                    work, base, longer, (folders[key_a], folders[key_b])
                )
                comparisons.append(
                    dict(
                        seed=seed,
                        redshift=z,
                        slope=slope,
                        from_periods=a,
                        to_periods=b,
                        adjacent=periods.index(b) == periods.index(a) + 1,
                        from_baseline=a == periods[0],
                        volume_response_change_pp=dv,
                        mass_response_change_pp=dm,
                        xHI_volume_change_pp=100.0
                        * (longer["xHI_volume"] - base["xHI_volume"]),
                        xHI_mass_change_pp=100.0
                        * (longer["xHI_mass"] - base["xHI_mass"]),
                        **scores,
                    )
                )
                if is_tail:
                    tail_fields.append(scores)
        signs = {responses[p]["volume_sign"] for p in tail}
        terminal.append(
            {
                "seed": seed,
                "redshift": z,
                "volume_response_pp": [
                    responses[p]["rising_minus_falling_volume_pp"] for p in periods
                ],
                "mass_response_pp": [
                    responses[p]["rising_minus_falling_mass_pp"] for p in periods
                ],
                "min_core_precision": min(
                    (s["precision"] for s in tail_fields if s["precision"] is not None),
                    default=None,
                ),
                "min_core_recall": min(
                    (s["recall"] for s in tail_fields if s["recall"] is not None),
                    default=None,
                ),
                **{
                    key: max(
                        (s[key] for s in tail_fields if s[key] is not None),
                        default=None,
                    )
                    for key in (
                        "max_primary_fractional_power_error",
                        "max_primary_normalized_fractional_power_error",
                    )
                },
                "terminal_volume_sign": next(iter(signs))
                if len(signs) == 1
                else "mixed",
                "max_abs_volume_response_change_pp": max(tail_shifts),
                "volume_slope_pass": max(tail_shifts) <= SLOPE_TOLERANCE_PP,
                "core_pass": all(s["core_pass"] for s in tail_fields),
                "strict_power_applicable": sum(
                    s["strict_power_pass"] is not None for s in tail_fields
                ),
                "field_comparisons": len(tail_fields),
                "field_pass": all(s["field_pass"] for s in tail_fields),
            }
        )

    info.update(
        terminal_periods=list(tail),
        terminal_scope=(
            "All pairs of the three longest tested domains, across both slopes and all coevals. "
            "Signed response sequences follow all entries in periods. Field extrema use defined values "
            "in terminal_periods. The sign is separate from the amplitude and field stability verdict."
        ),
        terminal_comparisons=terminal,
        terminal_stability_passed=all(
            r["field_pass"] and r["volume_slope_pass"] for r in terminal
        ),
        volume_slope_tolerance_pp=SLOPE_TOLERANCE_PP,
        primary_fractional_power_tolerance=0.05,
        max_relative_photon_residual=max(
            row["relative_photon_residual"] for row in neutral
        ),
    )
    work.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=work) as staging:
        for name, rows in (
            ("neutral_structure.csv", neutral),
            ("slope_response.csv", slopes),
            ("path_comparisons.csv", comparisons),
        ):
            path = Path(staging) / name
            _write_csv(path, rows)
            path.replace(work / name)
    write(work / "summary.json", info)
    return info
