"""Measure the native inputs used by the coeval photon-budget regression."""
import argparse
import csv
import sys
from pathlib import Path

import numpy as np


def measure(archive):
    with np.load(archive, allow_pickle=False) as data:
        neutral, source, atoms = (np.asarray(data[name], dtype=np.float64)
                                  for name in ("x", "s", "c"))
    if (neutral.ndim != 3 or not all(a.shape == neutral.shape and np.isfinite(a).all()
                                    for a in (neutral, source, atoms))
            or np.any((neutral < 0) | (neutral > 1)) or source.min() < 0 or atoms.min() <= 0):
        raise ValueError(f"Expected finite physical native fields at {archive}")
    return dict(native_mass=float(np.average(neutral, weights=atoms)),
                source_to_atoms=float(np.sum(source) / np.sum(atoms)),
                capacity_mean=float(atoms.mean()), native_volume=float(neutral.mean()),
                native_core=int(np.count_nonzero(neutral > .9)))


if __name__ == "__main__":
    args = argparse.ArgumentParser(description=__doc__)
    args.add_argument("--seed", required=True, type=int)
    args.add_argument("--native", required=True, type=Path)
    args.add_argument("--redshifts", required=True, nargs="+", type=float)
    a = args.parse_args()
    if len(set(a.redshifts)) != len(a.redshifts):
        args.error("Expected distinct coeval redshifts")
    writer = None
    for z in a.redshifts:
        row = dict(seed=a.seed, z=z, **measure(a.native/f"z{z:g}.npz"))
        if writer is None:
            writer = csv.DictWriter(sys.stdout, fieldnames=list(row))
            writer.writeheader()
        writer.writerow(row)
