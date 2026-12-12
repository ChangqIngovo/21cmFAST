"""Reproduce the extra z=6.5 training fields with the native finite-pulse solver.

The newtrain cohort varies photons per H at fixed geometry. The geometry cohort
varies density realizations with one budget per seed. Each also has independent
16³ examples at 0.87 photons per H. These two cohorts use 384 directions.
The finelearn and fineearly cohorts cover the late and earlier parts of the
8³ ionization sequence with 1536 directions. The finewide cohort uses 1536
directions at 16³ and 0.87 photons per H. All five are for training only.
The response follow-up adds four registered high-order splits and a later transition sample.
Use --split to prepare each of these. The default geometry cohort stays fixed.

Run list, prepare and verify with the same --split. Omit --split to put all
209 trajectories in a common --data directory. Independent workers may prepare
different --case identifiers in parallel. The ordered pilot handles checkpoint
recovery, locking, atomic publication and validation of each record.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from . import island_ordered_pilot as pilot

_CURVE = (0.89, 0.94, 0.98, 1.005, 1.012, 1.016, 1.020, 1.024)
_BUDGETS = (0.78, 0.85, 0.91, 0.96, 0.99, 1.01, 1.016, 1.02)
_EARLY = (0.8, 0.85, 0.89, 0.94, 0.97, 1.005)


def _cycle(first, count, energies, directions):
    return [
        (first + 4 * i, 6.5, energies[i % len(energies)], directions)
        for i in range(count)
    ]


NEWTRAIN = pilot._cases(
    [(96801001 + 4 * i, 6.5, e, 384) for i in range(6) for e in _CURVE],
    [96802001 + 4 * i for i in range(6)],
)
GEOMETRY = pilot._cases(
    _cycle(96803001, 20, _BUDGETS, 384),
    [96804001 + 4 * i for i in range(8)],
)
FINELEARN = pilot._cases(_cycle(96805001, 16, _CURVE, 1536), ())
FINEEARLY = pilot._cases(_cycle(96806001, 12, _EARLY, 1536), ())
FINEWIDE = {
    f"{seed}_N16_z6.5_E0.87_d1536_p8": (seed, "N16", 6.5, 0.87, 1536)
    for seed in (96807001, 96807005, 96807009)
}
COARSE = NEWTRAIN | GEOMETRY
FINE = FINELEARN | FINEEARLY
TRAIN = COARSE | FINE | FINEWIDE


def _late(energies):
    return pilot._cases(
        [(96808001 + 4 * i, 6.5, e, 1536) for i in range(6) for e in energies], ()
    )


RESERVOIR = _late((0.84, 0.90, 0.95, 0.99, 1.005, 1.017))
KNEE = _late((1.012, 1.020, 1.024))
PULSE32 = pilot._cases(
    [
        (96809001 + 4 * i, z, e, 1536)
        for i in range(12)
        for z, e in ((7.0, 0.72), (8.0, 0.55), (9.0, 0.45))
    ],
    (),
)
WIDEEXTRA = {
    f"{seed}_N16_z6.5_E0.87_d1536_p8": (seed, "N16", 6.5, 0.87, 1536)
    for seed in (96810001, 96810005, 96810009, 96810013)
}
RESPONSE = {
    "reservoir": RESERVOIR,
    "knee": KNEE,
    "pulse32": PULSE32,
    "wideextra": WIDEEXTRA,
}
TRANSITION = pilot._cases(
    [
        (96811001 + 4 * i, 6.5, e, 1536)
        for i in range(6)
        for e in (0.88, 0.94, 0.99, 1.01, 1.018)
    ],
    (),
)
ENSEMBLE = pilot._cases(
    _cycle(96812001, 48, (0.84, 0.89, 0.94, 0.97, 0.99, 1.005, 1.012, 1.019), 1536), ()
)
TAIL7 = pilot._cases(
    [
        (96813001 + 4 * i, 6.5, e, 1536)
        for i in range(12)
        for e in (
            (0.86, 0.96, 1.008),
            (0.90, 0.995, 1.016),
            (0.92, 1.003, 1.020),
            (0.94, 0.985, 1.012),
        )[i % 4]
    ],
    (),
)
SPLITS = {
    "tail7": TAIL7,
    "ensemble6": ENSEMBLE,
    "transition": TRANSITION,
    **RESPONSE,
    "newtrain": NEWTRAIN,
    "geometry": GEOMETRY,
    "finelearn": FINELEARN,
    "fineearly": FINEEARLY,
    "finewide": FINEWIDE,
}


def verify(data: Path, cases: dict) -> dict:
    """Validate named records and hash their physical arrays in stable order."""
    digest = hashlib.sha256()
    worst = 0.0
    for name, case in sorted(cases.items()):
        row = pilot._read(data / "records" / f"{name}.npz", case)
        digest.update(name.encode("ascii") + b"\0")
        for key in ("s", "c", "xhi_stages", "unabsorbed_per_H"):
            digest.update(np.ascontiguousarray(row[key], dtype="<f8"))
        atoms = row["c"].sum(dtype=np.longdouble)
        emitted = row["s"].sum(dtype=np.longdouble) * row["stages"][1:] / 32
        absorbed = np.sum(
            row["c"] * (1 - row["xhi_stages"][1:]),
            axis=(1, 2, 3),
            dtype=np.longdouble,
        )
        total = absorbed + atoms * row["unabsorbed_per_H"][1:].astype(np.longdouble)
        worst = max(worst, float(np.max(np.abs(total - emitted) / emitted)))
    return {
        "records": len(cases),
        "seeds": len({case[0] for case in cases.values()}),
        "max_relative_photon_residual": worst,
        "field_sha256": digest.hexdigest(),
    }


def main(argv: list[str] | None = None) -> None:
    """List identifiers, generate new labels or audit existing trajectories."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    for action in ("list", "prepare", "verify"):
        command = sub.add_parser(action)
        command.add_argument("--split", choices=tuple(SPLITS))
        if action != "list":
            command.add_argument("--data", type=Path, required=True)
            command.add_argument("--case", action="append", help="Repeat IDs from list")
        if action == "prepare":
            command.add_argument("--threads", type=int, choices=range(1, 33), default=1)
    args = parser.parse_args(argv)
    cases = SPLITS.get(args.split, TRAIN)
    if args.action == "list":
        print(*cases, sep="\n")  # noqa: T201
        return
    if args.case:
        if unknown := set(args.case).difference(cases):
            parser.error(f"Unregistered case(s) for this split: {sorted(unknown)}")
        cases = {name: cases[name] for name in args.case}
    if args.action == "prepare":
        for name, case in cases.items():
            pilot._prepare(args.data, name, case, args.threads)
    else:
        print(json.dumps(verify(args.data, cases), indent=2))  # noqa: T201


if __name__ == "__main__":
    main()
