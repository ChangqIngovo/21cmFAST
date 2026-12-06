"""Finite-reach learned interaction with separately audited absorbed, escaped and unprocessed photons."""
import hashlib
import json
from pathlib import Path

import numpy as np

from research.pc_transfer_emulator.fesc_validation.protocol import MODEL_SHA256
from research.pc_transfer_emulator.opacity_network import hybrid


def solve_frozen(source, capacity, *, redshift, box_len, threads, model_path, expected_sha256=MODEL_SHA256,
                 inventory=None):
    """Read the surviving neutral inventory directly. Counts use native mean-cell units."""
    raw_model = Path(model_path).read_bytes()
    model_sha = hashlib.sha256(raw_model).hexdigest()
    if model_sha != expected_sha256:
        raise ValueError(f"Unexpected finite opacity checkpoint {model_sha}")
    capture = {"inventory": inventory} if inventory is not None else {}
    y, reserve, audit = hybrid.predict(json.loads(raw_model), source, capacity, redshift, box=box_len,
                                       threads=threads, finite_readout=True, **capture)
    if not np.isfinite(y).all() or np.any((y < 0.) | (y > 1.)):
        raise ValueError("Invalid transported neutral fraction")

    # Independently recount the grid actually returned, including the two
    # finite transport counters. No subtraction of extensive totals sets y.
    photons = np.sum(source, dtype=np.longdouble)
    c = np.asarray(capacity, dtype=np.longdouble)
    absorbed = np.sum(c * (1 - np.asarray(y, dtype=np.longdouble)))
    neutral = np.sum(c * y)
    escaped, pending = np.longdouble(audit["escaped"]), np.longdouble(audit["unprocessed"])
    residual = (photons - absorbed - escaped - pending) / (photons or 1.)
    if (not np.isfinite(residual) or abs(residual) > 1.e-10
            or abs(escaped + pending - reserve) > 8*np.finfo(float).eps * max(1., photons)):
        raise ValueError(f"Finite learned photon ledger fails on the returned grid: {residual}")
    return y, dict(audit, absorbed=float(absorbed), emitted=float(photons), total_capacity=float(c.sum()),
                   neutral_atoms=float(neutral), relative_ledger=float(abs(residual)),
                   model_sha256=model_sha)


def main():
    import argparse
    from tempfile import NamedTemporaryFile
    from research.pc_transfer_emulator.gadi_campaign.protocol import MODEL_PATH, MODEL_SHA256 as RELEASE_SHA

    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--native", type=Path, required=True, help="Archive containing s (photons) and c (hydrogen)")
    cli.add_argument("--z", type=float, required=True)
    cli.add_argument("--box", type=float, default=256., help="Box length in cMpc")
    cli.add_argument("--threads", type=int, default=1, choices=range(1, 33), metavar="1..32")
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--model", type=Path)
    cli.add_argument("--model-sha256", help="Defaults to the production hash for an explicit model path")
    args = cli.parse_args()
    if args.output.resolve() == args.native.resolve():
        cli.error("Choose an output path separate from the native input")
    model = args.model if args.model is not None else Path(__file__).resolve().parents[3] / MODEL_PATH
    expected = args.model_sha256 or (MODEL_SHA256 if args.model is not None else RELEASE_SHA)
    with np.load(args.native, allow_pickle=False) as inputs:
        pred, audit = solve_frozen(inputs["s"], inputs["c"], redshift=args.z, box_len=args.box,
                                   threads=args.threads, model_path=model, expected_sha256=expected)
    audit.update(redshift=args.z, box_cMpc=args.box)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as temp:
        dest = Path(temp.name)
        try:
            np.savez(temp, xHI=pred, audit=json.dumps(audit, allow_nan=False))
        except Exception:
            dest.unlink(missing_ok=True)
            raise
    dest.replace(args.output)
    print(json.dumps(audit, allow_nan=False))


if __name__ == "__main__":
    main()
