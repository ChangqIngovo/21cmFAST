"""Check unit scaling and periodic translations on small, clumpy inputs."""

import argparse
import csv
from pathlib import Path

import numpy as np

from . import island_event as event


def audit(first: int = 90, count: int = 24) -> list:
    """Measure origin sensitivity before fitting or projection.

    Parameters
    ----------
    first, count : int
        Random generator seeds for 8³ numerical fixtures. They are
        independent of the 32³ synthetic IC convention.
    """
    if first < 0 or count < 1:
        raise ValueError("Choose nonnegative seed and positive count")
    rows = []
    for seed in range(first, first + count):
        rng = np.random.default_rng(seed)
        c = rng.uniform(0.7, 1.3, (8,) * 3)
        s = (rng.random(c.shape) < 0.03) * rng.uniform(10, 45, c.shape)
        if s.any():
            s *= 0.93 * c.sum() / s.sum()
        s += 0.012 * c
        energy = (0.87, 0.95, 0.98, 1.02)[seed % 4]
        s *= energy * c.sum() / s.sum()
        shift = (seed % 7 + 1, -3, 2)
        axes = (0, 1, 2)
        for limit in (None, 0.03):
            for k in ("event", "start", "carry"):
                opts = {
                    "min_fraction": 0.0,
                    "weak_limit": limit,
                    "carry": k == "carry",
                    "freeze_incoming": k != "event",
                }
                x, a = event.encode(s, c, **opts)
                y, b = event.encode(
                    *(np.roll(4 * v, shift, axes) for v in (s, c)), **opts
                )
                rows.append(
                    {
                        "seed": seed,
                        "energy": energy,
                        "graph": k,
                        "limit": limit or 0.0,
                        "max_error": float(np.max(abs(y - np.roll(x, shift, axes)))),
                        "max_abs_raw_defect": max(
                            abs(d["raw_defect_per_H"]) for d in (a, b)
                        ),
                        "exit_difference": abs(a["exit_per_H"] - b["exit_per_H"]),
                    }
                )
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new output path")
    results = audit()
    with args.output.open("x", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=list(results[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(results)
