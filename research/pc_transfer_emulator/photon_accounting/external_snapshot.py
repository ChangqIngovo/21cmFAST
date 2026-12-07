"""Run the original SCRIPT or pyC2Ray hydrogen kernels on a native L256 photon grid.

The source is cumulative escaped photons in units of the mean H count in a cell;
capacity is 1 + delta. Coarsening both by block means preserves their integrated
physical counts. C2-Ray provides a frozen, constant-emission exposure.
"""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from research.pc_analytic import c2ray_reference
from research.pc_analytic.packed_reference import CAMPAIGN_NH, CAMPAIGN_SIGMA
from research.pc_script_reference import kernel
from research.pc_transfer_emulator.photon_accounting.resolution_response import (
    block_mean,
)


def read_field(path, key):
    """Load one numeric cube from a .npy file or .npz archive."""
    if path.suffix == ".npy":
        return np.load(path, allow_pickle=False)
    with np.load(path, allow_pickle=False) as archive:
        return archive[key]


def digest(array):
    """Hash the grid in C indexing order at its supplied precision."""
    return hashlib.sha256(np.ascontiguousarray(array)).hexdigest()


def main():
    """Run one external kernel and save its field and provenance receipt."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("method", choices=("script", "c2ray"))
    p.add_argument("source", type=Path, help="A .npy array or a .npz archive")
    p.add_argument("output", type=Path, help="New directory for this run")
    p.add_argument("--capacity", type=Path, help="Defaults to the source archive")
    p.add_argument("--source-key", default="source")
    p.add_argument("--capacity-key", default="capacity")
    p.add_argument("--redshift", type=float, required=True)
    p.add_argument("--box", type=float, default=256.0, help="Comoving Mpc")
    p.add_argument("--grid", type=int, help="New side length, defaults to native")
    p.add_argument("--upstream", type=Path, help="Pinned pyC2Ray checkout")
    p.add_argument(
        "--precondition",
        action="store_true",
        help="Precondition C2-Ray opacity iteration",
    )
    p.add_argument(
        "--tile-sources",
        action="store_true",
        help="Use source-centred tiles for C2-Ray, falling back to the full grid",
    )
    p.add_argument(
        "--source-threads",
        type=int,
        default=1,
        help="OpenMP workers for C2-Ray sources",
    )
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--tolerance", type=float, default=1e-6)
    p.add_argument("--max-iterations", type=int, default=1500)
    p.add_argument("--timeout", type=float, default=36000, help="Seconds per run")
    args = p.parse_args()
    if args.source.suffix == ".npy" and args.capacity is None:
        p.error("Pass --capacity when the source is a .npy array")
    if (
        not np.isfinite(args.box)
        or args.box <= 0
        or not np.isfinite(args.redshift)
        or args.redshift < 0
    ):
        p.error("Expected positive box length and nonnegative redshift")
    source_path = args.source
    capacity_path = args.capacity or args.source
    source = read_field(source_path, args.source_key)
    capacity = read_field(capacity_path, args.capacity_key)
    if (
        source.shape != capacity.shape
        or source.ndim != 3
        or len(set(source.shape)) != 1
    ):
        p.error("Source and capacity must be matching cubic fields")
    if (
        not np.isfinite(source).all()
        or np.any(source < 0)
        or not np.isfinite(capacity).all()
        or np.any(capacity <= 0)
    ):
        p.error(
            "Source must be finite and nonnegative, and capacity finite and positive"
        )
    fine_n = source.shape[0]
    n = fine_n if args.grid is None else args.grid
    if n < 1 or n > fine_n or fine_n % n:
        p.error("The requested grid must divide the input grid")
    receipt = {
        "parent_grid": fine_n,
        "run_grid": n,
        "box_cMpc": args.box,
        "redshift": args.redshift,
        "parent_source_sha256": digest(source),
        "parent_capacity_sha256": digest(capacity),
        "parent_source_dtype": str(source.dtype),
        "parent_capacity_dtype": str(capacity.dtype),
    }
    if n != fine_n:
        source, capacity = block_mean(source, n), block_mean(capacity, n)
    receipt.update(
        source_sha256=digest(source),
        capacity_sha256=digest(capacity),
        emitted_per_H=float(source.sum(dtype=float) / capacity.sum(dtype=float)),
    )
    args.output.mkdir(parents=True, exist_ok=False)
    if args.method == "script":
        q, audit = kernel.run(
            source,
            capacity,
            build_dir=args.output / "build",
            timeout_seconds=args.timeout,
        )
        if not audit["passed"]:
            raise ValueError(
                f"SCRIPT photon ledger failed: {audit['relative_residual']}"
            )
        neutral = 1.0 - q
    else:
        result = c2ray_reference.run(
            source,
            capacity,
            box_len=args.box,
            redshift=args.redshift,
            nH_mean_comoving_cm3=CAMPAIGN_NH,
            sigma_cm2=CAMPAIGN_SIGMA,
            exposure_steps=args.steps,
            tolerance=args.tolerance,
            max_iterations=args.max_iterations,
            upstream=args.upstream,
            timeout=args.timeout,
            workdir=args.output / "native",
            precondition=args.precondition,
            tile_sources=args.tile_sources,
            source_threads=args.source_threads,
        )
        neutral, audit = result["xHI"], result["audit"]
    receipt.update(
        method=args.method,
        volume_neutral=float(neutral.mean(dtype=float)),
        mass_neutral=float(np.average(neutral, weights=capacity.astype(float))),
        xHI_sha256=digest(neutral),
        audit=audit,
    )
    np.save(args.output / "xHI.npy", neutral, allow_pickle=False)
    (args.output / "summary.json").write_text(
        json.dumps(receipt, allow_nan=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    main()
