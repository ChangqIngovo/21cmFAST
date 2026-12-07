"""Replay the frozen collision and retain its escaped and retired photon counters."""
import argparse
import ctypes
import json
from pathlib import Path

import numpy as np

from research.pc_analytic.solver import _angles
from research.pc_transfer_emulator.causal_opaque import packed
from . import run


def replay(source, capacity, z, *, box, threads=1):
    """Return a measured fully ionized field and its directional photon inventory."""
    s, c = (np.ascontiguousarray(value, dtype=np.float64) for value in (source, capacity))
    if (s.ndim != 3 or s.shape != c.shape or len(set(s.shape)) != 1
            or len(s) not in (8, 16, 32, 64, 128) or not np.isfinite(s).all()
            or not np.isfinite(c).all() or s.min() < 0 or c.min() <= 0
            or not np.isfinite([z, box]).all() or z < 0 or box <= 0
            or type(threads) is not int or not 1 <= threads <= 32):
        raise ValueError("Invalid coeval photon inputs, geometry or thread count")

    model = json.loads((run.HERE / "model.json").read_text())
    values = tuple(run.basis(np.r_[0., run.KNOTS, 1.]) @ model["coefficients"])
    kernel = packed.compile_kernel(run.HERE / "hybrid.cpp", values)
    kernel.set_prefix_override.argtypes = [ctypes.c_int]
    kernel.set_prefix_override.restype = None
    kernel.set_prefix_override(0)
    direction, weights = _angles(96, None, None)
    absorbed = np.zeros_like(c)
    remaining = np.zeros(1, dtype=np.longdouble)
    escaped = np.zeros(len(weights), dtype=np.float64)
    crossings = ctypes.c_int(0)
    opacity = run.CAMPAIGN_NH * run.CAMPAIGN_SIGMA * (1.+z)**2 * (box/len(c)) * run.MPC_CM
    code = kernel.pc_packed_reference(
        len(c), threads, s.ctypes.data, weights.ctypes.data, c.ctypes.data, direction.ctypes.data,
        opacity, 1.e-7, absorbed.ctypes.data, remaining.ctypes.data,
        escaped.ctypes.data, ctypes.byref(crossings))
    if code:
        raise RuntimeError(f"Transparent-tail learned transport returned {code}")
    if not np.array_equal(absorbed, c):
        raise ValueError("The measured learned field still contains neutral hydrogen")
    emitted = np.sum(s, dtype=np.longdouble)
    reserve = remaining[0] + np.sum(escaped, dtype=np.longdouble)
    signed = (emitted - absorbed.sum(dtype=np.longdouble) - reserve) / (emitted or 1.)
    if (not np.isfinite(escaped).all() or not np.isfinite(signed) or np.any(escaped < 0)
            or remaining[0] < 0 or abs(signed) > 1.e-10):
        raise RuntimeError(f"Invalid measured photon inventory, relative ledger {signed}")
    return dict(p=1.-absorbed/c, reserve=float(reserve), escaped_per_direction=escaped,
                retired_photons=float(remaining[0]), emitted_photons=float(emitted),
                absorbed_photons=float(absorbed.sum(dtype=np.longdouble)),
                signed_relative_ledger=float(signed), propagation_events=crossings.value)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--native", type=Path, required=True)
    cli.add_argument("--output", type=Path, required=True)
    cli.add_argument("--z", type=float, required=True)
    cli.add_argument("--box", type=float, required=True)
    cli.add_argument("--threads", type=int, default=1)
    args = cli.parse_args()
    with np.load(args.native, allow_pickle=False) as f:
        result = replay(f["s"], f["c"], args.z, box=args.box, threads=args.threads)
    run.archive(args.output, **result)
