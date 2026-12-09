"""Generate and audit matched high-angle training, validation and blind coevals."""

import argparse
import fcntl
import json
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np

from research.pc_transfer_emulator.validated.run import archive, write

from . import final_teacher_check as teacher
from . import island_emulator as baseline
from . import island_generalization as earlier
from . import island_pilot as pilot

TRAIN = earlier.TRAIN
VALIDATION = earlier.VALIDATION
BLIND = (92073101, 92073119, 92073137)
CONFIRM = (92073203, 92073221, 92073239)
REGRESSION = earlier.BLIND
SPLITS = {"train": TRAIN, "validation": VALIDATION, "blind": BLIND, "confirm": CONFIRM}
PREFIX_DOSES = (8, 16, 20, 24, 28, 30, 31)
DIRECTIONS = (384, 1536)
SEEDS = (*TRAIN, *VALIDATION, *BLIND, *CONFIRM)


def _identity(seed, directions, source, capacity):
    return {
        "seed": seed,
        "q": directions,
        "source_sha": teacher._digest(source),
        "capacity_sha": teacher._digest(capacity),
        "box_len": pilot.BOX,
        "redshift": pilot.REDSHIFT,
        "periods": 8,
        "doses": 32,
    }


def _read(work, seed, directions, source, capacity, dose=32):
    if seed not in (*SEEDS, *REGRESSION) or directions not in DIRECTIONS:
        raise ValueError("Unregistered teacher seed or angle count")
    if dose != 32 and dose not in PREFIX_DOSES:
        raise ValueError("Unknown checkpoint exposure")
    case = work / f"seed{seed}" / f"d{directions}"
    path = (
        case / "checkpoint.npz"
        if dose == 32
        else case / "prefix" / f"dose{dose:02d}.npz"
    )
    with np.load(path, allow_pickle=False) as a:
        state, ions = json.loads(str(a["state"])), a["ions"]
    seal = state.pop("checksum")
    if (
        seal != teacher._checksum(state)
        or state["completed"] != dose
        or state["identity"] != _identity(seed, directions, source, capacity)
        or state["ions_sha256"] != teacher._digest(ions)
        or ions.shape != capacity.shape
        or not np.isfinite(ions).all()
        or np.any(ions < 0)
        or np.any(ions > capacity)
    ):
        raise ValueError(f"Invalid or unfinished high-angle checkpoint at {path}")
    emitted = np.sum(source, dtype=np.longdouble) * (dose / 32)
    atoms = np.sum(capacity, dtype=np.longdouble)
    absorbed = np.sum(ions, dtype=np.longdouble)
    escaped, pending = state["escaped"], state["pending"]
    unseen = escaped + pending
    residual = float(abs(emitted - absorbed - escaped - pending) / emitted)
    if (
        not np.isfinite([pending, escaped, residual]).all()
        or min(escaped, pending) < 0
        or residual > 2e-10
    ):
        raise ValueError(f"Independent photon ledger failed at {path}")
    return 1.0 - ions / capacity, {
        "seed": seed,
        "directions": directions,
        "completed_doses": dose,
        "source_scale": dose / 32,
        "emitted": float(emitted),
        "atoms": float(atoms),
        "absorbed": float(absorbed),
        "escaped": escaped,
        "pending": pending,
        "unabsorbed": unseen,
        "unabsorbed_per_H": float(unseen / atoms),
        "relative_residual": residual,
        "checkpoint_sha256": seal,
        "source_sha256": state["identity"]["source_sha"],
        "capacity_sha256": state["identity"]["capacity_sha"],
    }


def prefix(work: Path, seed: int, dose: int, directions: int = 1536) -> tuple:
    """Return a saved exposure and its ledger; a missing historical prefix raises FileNotFoundError.

    The source scale is dose/32 with fixed native hydrogen capacity at z=6.5.
    Earlier exposures follow identical source increments and do not model a
    change in cosmological redshift. They are not 32-dose recalculations.
    """
    source, capacity = pilot._draw(seed)
    return _read(work, seed, directions, source, capacity, dose)


def ledger(work: Path, seed: int, directions: int = 1536) -> dict:
    """Reconstruct physical photon counts from the two independently tracked reservoirs."""
    source, capacity = pilot._draw(seed)
    return _read(work, seed, directions, source, capacity)[1]


def sample(work: Path, seed: int, threads: int = 1) -> tuple:
    """Return native fields, frozen forecast and fine/coarse labels reconstructed from completed doses."""
    source, capacity = pilot._draw(seed)
    check, _ = _read(work, seed, 384, source, capacity)
    ref, _ = _read(work, seed, 1536, source, capacity)
    prior, reserve = baseline.frozen(
        source, capacity, redshift=pilot.REDSHIFT, box_len=pilot.BOX, threads=threads
    )
    return seed, source, capacity, prior, reserve, ref, check


def prepare(work: Path, seed: int, threads: int = 2, reuse: Path | None = None) -> None:
    """Prepare one native realization and both finite-path teacher labels, resuming prior doses.

    A completed 384-direction training or validation checkpoint from the previous
    experiment may be reused after verifying all photon and input fingerprints.
    """
    if seed not in SEEDS or not 1 <= threads <= 32:
        raise ValueError("Unknown realization or unsupported thread count")
    folder = work / f"seed{seed}"
    folder.mkdir(parents=True, exist_ok=True)
    source, capacity = pilot._draw(seed)
    with (folder / "prepare.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if reuse and seed in (*TRAIN, *VALIDATION):
            path = folder / "d384" / "checkpoint.npz"
            if not path.exists():
                _read(reuse, seed, 384, source, capacity)
                path.parent.mkdir(exist_ok=True)
                with NamedTemporaryFile(dir=path.parent, delete=False) as stream:
                    stream.write(
                        (reuse / f"seed{seed}" / "d384" / "checkpoint.npz").read_bytes()
                    )
                Path(stream.name).replace(path)
        source_archive = folder / "inputs.npz"
        archive(source_archive, s=source, c=capacity)
        ledgers = {}
        for order in DIRECTIONS:
            case = folder / f"d{order}"
            case.mkdir(exist_ok=True)
            teacher._solve_doses(
                source,
                capacity,
                pilot.REDSHIFT,
                pilot.BOX,
                (8, order, 32),
                threads,
                case,
                _identity(seed, order, source, capacity),
                folded=True,
                retain_doses=PREFIX_DOSES,
            )
            field, ledgers[order] = _read(work, seed, order, source, capacity)
            archive(folder / f"xhi{order}.npz", xHI=field)
        write(folder / "inventory.json", ledgers)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--reuse", type=Path)
    cli.add_argument("--threads", type=int, default=2)
    cli.add_argument("--seed", type=int, choices=SEEDS)
    args = cli.parse_args()
    for number in (args.seed,) if args.seed is not None else SEEDS:
        prepare(args.work, number, args.threads, args.reuse)
