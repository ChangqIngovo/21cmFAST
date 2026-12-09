"""Prepare independent synthetic transport labels for testing neutral-island forecasts."""

import argparse
import fcntl
import json
import sys
from pathlib import Path

import numpy as np

from research.pc_transfer_emulator.validated.run import archive, write

from . import island_pilot as pilot

TRAIN = (*pilot.TRAIN, 91064011, 91064013)
VALIDATION = (pilot.VALIDATION, 91064009)
BLIND = (91064021, 91064039, 91064057)
SPLITS = {"train": TRAIN, "validation": VALIDATION, "blind": BLIND}


def angular_pair(seed: int) -> tuple[int, int]:
    """Return the two angular orders allocated to a prespecified realization."""
    if seed in TRAIN or seed in VALIDATION:
        return 96, 384
    if seed in BLIND:
        return 384, 1536
    raise ValueError(f"Seed {seed} is outside the neutral-island experiment")


def prepare(work: Path, seed: int, threads: int = 1) -> None:
    """Generate one source draw and both transport fields, resuming each at its last dose.

    Parameters
    ----------
    work : Path
        Root containing one subdirectory per seed.
    seed : int
        One of the fixed training, validation or blind realizations.
    threads : int
        OpenMP threads per transport calculation.
    """
    coarse, fine = angular_pair(seed)
    if not 1 <= threads <= 32:
        raise ValueError("Choose between 1 and 32 OpenMP threads")
    folder = work / f"seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    with (folder / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        fields, ledgers = pilot._sample(work, seed, coarse, fine, threads)
        _, source, capacity, _, _, ref, check = fields
        archive(folder / "inputs.npz", s=source, c=capacity)
        for order, xhi in ((coarse, check), (fine, ref)):
            archive(folder / f"xhi{order}.npz", xHI=xhi)
        write(folder / "ledgers.json", ledgers)


def sample(work: Path, seed: int, threads: int = 1) -> tuple:
    """Read a completed source, frozen forecast and independently audited transport pair.

    Returns the seed, source, capacity, frozen xHI, frozen unabsorbed photon count,
    fine xHI and coarse xHI. All xHI fields share the same periodic 16³ grid in a
    32 cMpc box at z=6.5. The teacher reconstructs xHI from its signed completed
    checkpoints and independently verifies the photon ledger.
    """
    coarse, fine = angular_pair(seed)
    for order in (coarse, fine):
        path = work / f"seed{seed}" / f"d{order}" / "checkpoint.npz"
        with np.load(path, allow_pickle=False) as checkpoint:
            if json.loads(str(checkpoint["state"]))["completed"] != 32:
                raise ValueError(f"Transport is incomplete at {path}")
    fields, _ = pilot._sample(work, seed, coarse, fine, threads)
    return fields


def main() -> None:
    """Build both angular orders for a single seed or the entire comparison."""
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--seed", type=int, choices=(*TRAIN, *VALIDATION, *BLIND))
    cli.add_argument("--threads", type=int, default=1)
    args = cli.parse_args()
    for seed in (
        (args.seed,) if args.seed is not None else (*TRAIN, *VALIDATION, *BLIND)
    ):
        prepare(args.work, seed, args.threads)
        sys.stdout.write(
            f"Completed seed {seed} at angular orders {angular_pair(seed)}\n"
        )


if __name__ == "__main__":
    main()
