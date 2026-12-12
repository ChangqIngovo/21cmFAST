"""Generate an independent fixed-density, variable-yield cross-redshift stress test."""

import argparse
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter

from research.pc_transfer_emulator.validated.run import write

from . import final_teacher_check as teacher

# This is a controlled yield sequence, not a cosmological emissivity history.
EPOCHS = (
    (20.0, 0.03),
    (12.0, 0.18),
    (9.0, 0.45),
    (7.0, 0.72),
    (6.5, 0.90),
    (5.0, 1.12),
    (3.0, 1.65),
)
ARMS = ("dense", "diffuse")
SEED, BOX = 94788173, 16.0
DEVELOPMENT_SEED = 94788011


def native(
    z: float, arm: str, seed: int = SEED, *, yield_per_h: float | None = None
) -> tuple:
    """Construct two budget-matched source distributions at fixed cell size (2 cMpc)."""
    if arm not in ARMS:
        raise ValueError(arm)
    eta = dict(EPOCHS)[z] if yield_per_h is None else float(yield_per_h)
    if not np.isfinite(eta) or eta < 0:
        raise ValueError("Invalid yield per H")
    rng = np.random.default_rng(seed)
    noise = rng.normal(size=(8,) * 3)
    density = gaussian_filter(noise, 1.15, mode="wrap")
    density = (density - density.mean()) / density.std()
    c = np.exp(0.36 * density + 0.11 * noise)
    c /= c.mean()
    rate = np.exp(0.85 * density)
    sources = rng.poisson(0.45 * rate / rate.mean()) + 0.015 * rate
    sources *= np.exp((0.45 if arm == "dense" else -0.45) * density)
    return sources * (eta * c.sum() / sources.sum()), c


def _identity(seed, arm, z, order, source, capacity):
    return {
        "seed": seed,
        "arm": arm,
        "z": z,
        "box": BOX,
        "directions": order,
        "s": teacher._digest(source),
        "c": teacher._digest(capacity),
        "doses": 32,
        "periods": 8,
    }


def prepare(
    work: Path, z: float, arm: str, threads: int = 1, *, seed: int = SEED
) -> None:
    """Resume folded 8L reference calculations at 384 and 1536 directions."""
    s, c = native(z, arm, seed)
    root = work / f"z{z:g}_{arm}"
    root.mkdir(parents=True, exist_ok=True)
    ledgers = {}
    for d in (384, 1536):
        ident = _identity(seed, arm, z, d, s, c)
        place = root / f"d{d}"
        place.mkdir(exist_ok=True)
        _, ledgers[d] = teacher._solve_doses(
            s, c, z, BOX, (8, d, 32), threads, place, ident, folded=True
        )
    write(root / "ledger.json", ledgers)


def read(
    work: Path, z: float, arm: str, *, seed: int = SEED, separate_inventory=False
) -> tuple:
    """Read the finite-exposure fields once the transport has finished."""
    root = work / f"z{z:g}_{arm}"
    if not (root / "ledger.json").is_file():
        raise FileNotFoundError(root)
    s, c = native(z, arm, seed)
    fields, ledgers = [], []
    for d in (384, 1536):
        with np.load(root / f"d{d}" / "checkpoint.npz", allow_pickle=False) as f:
            state = json.loads(str(f["state"]))
            ions = f["ions"]
        seal = state.pop("checksum")
        if (
            state["completed"] != 32
            or state["identity"] != _identity(seed, arm, z, d, s, c)
            or ions.shape != c.shape
            or not np.isfinite(ions).all()
            or np.any((ions < 0) | (ions > c))
            or state["ions_sha256"] != teacher._digest(ions)
            or teacher._checksum(state) != seal
        ):
            raise ValueError("Stale epoch checkpoint")
        escaped, pending = state["escaped"], state["pending"]
        residual = abs(
            s.sum(dtype=np.longdouble)
            - ions.sum(dtype=np.longdouble)
            - escaped
            - pending
        )
        if (
            not np.isfinite([escaped, pending, residual]).all()
            or min(escaped, pending) < 0
            or residual > 2e-10 * s.sum()
        ):
            raise ValueError("Epoch photon inventory disagrees with the spatial field")
        fields.append(1 - ions / c)
        ledgers.append(
            {"escaped": escaped, "pending": pending, "unabsorbed": escaped + pending}
        )
    return (
        s,
        c,
        fields[1],
        fields[0],
        (ledgers[1] if separate_inventory else ledgers[1]["unabsorbed"]),
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--work", type=Path, required=True)
    cli.add_argument("--arm", choices=ARMS, required=True)
    cli.add_argument("--threads", type=int, default=1)
    cli.add_argument("--development", action="store_true")
    args = cli.parse_args()
    for redshift, _ in EPOCHS:
        prepare(
            args.work,
            redshift,
            args.arm,
            args.threads,
            seed=DEVELOPMENT_SEED if args.development else SEED,
        )
