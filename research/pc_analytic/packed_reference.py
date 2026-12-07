"""Replay the frozen 96-direction, 32-dose PC teacher with lossless packed rays.

For an L256 campaign native archive with source ``s`` and capacity ``c``::

    python -m research.pc_analytic.packed_reference native.npz paired.npz \
        --box 256 --redshift 6.25 --threads 32

The output NPZ contains ``s``, ``c``, the PC target ``t``, optional native ES
``x``, and the JSON string ``audit``. The command accepts overrides for the
campaign's comoving absorber density and effective photoionization cross section.
The finite-opacity characteristic solve begins with entirely neutral gas, uses a
source-centred periodic tracing cube and supports power-of-two grids from 4 to 128.
"""
from __future__ import annotations

import argparse
import ctypes
import hashlib
import json
import os
import shutil
import subprocess
import tempfile
import time
from functools import lru_cache
from pathlib import Path

import numpy as np

from research.pc_analytic.solver import _angles
from research.pc_matched.rt import MPC_CM

CAMPAIGN_NH = 2.06445302513783e-7
CAMPAIGN_SIGMA = 2.7173135802469135e-18
TOLERANCE = 1.e-7


@lru_cache(maxsize=1)
def _library():
    source = Path(__file__).with_suffix(".cpp")
    compiler = shutil.which(os.environ.get("CXX", "g++"))
    if compiler is None:
        raise RuntimeError("Packed reference requires a C++17/OpenMP compiler")
    flags = ["-O3", "-std=c++17", "-fopenmp", "-fPIC", "-shared"]
    with tempfile.TemporaryDirectory(prefix="pc_packed_reference_") as tmp:
        binary = Path(tmp) / "packed.so"
        subprocess.run([compiler, *flags, str(source), "-o", str(binary)], check=True)
        library = ctypes.CDLL(str(binary))
    pointer = ctypes.c_void_p
    library.pc_packed_reference.argtypes = ([ctypes.c_int]*2 + [pointer]*4
                                            + [ctypes.c_double]*2 + [pointer]*4)
    library.pc_packed_reference.restype = ctypes.c_int
    identity = {p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (source, source.with_name("transport_kernel.cpp"))}
    return library, identity


def solve(source, capacity, *, box_len, redshift, nH_mean_comoving_cm3=CAMPAIGN_NH,
          sigma_cm2=CAMPAIGN_SIGMA, threads=1):
    """Return the neutral fraction field and a photon audit for one native coeval."""
    source, capacity = (np.ascontiguousarray(a, dtype=np.float64) for a in (source, capacity))
    if source.ndim != 3 or source.shape != capacity.shape or len(set(source.shape)) != 1:
        raise ValueError("Source and capacity must have identical cubic shapes")
    side = source.shape[0]
    if side < 4 or side > 128 or side & (side-1):
        raise ValueError("The packed reference supports power-of-two sides from 4 to 128")
    if (not np.isfinite(source).all() or not np.isfinite(capacity).all()
            or np.any(source < 0) or np.any(capacity <= 0)):
        raise ValueError("Expected nonnegative photon counts and strictly positive atom counts")
    if (not np.isfinite([box_len, redshift, nH_mean_comoving_cm3, sigma_cm2]).all()
            or box_len <= 0 or redshift < 0 or nH_mean_comoving_cm3 <= 0 or sigma_cm2 < 0):
        raise ValueError("Invalid box length, redshift, absorber density or cross section")
    if type(threads) is not int or not 1 <= threads <= 256:
        raise ValueError("Threads must be an integer from 1 to 256")
    opacity = sigma_cm2*nH_mean_comoving_cm3*(1. + redshift)**2*(box_len/side*MPC_CM)
    if not np.isfinite(opacity):
        raise ValueError("Optical depth exceeds the supported range")
    prescribed = np.sum(source, dtype=np.longdouble)
    atom_total = np.sum(capacity, dtype=np.longdouble)
    if max(prescribed, atom_total) > np.finfo(float).max:
        raise ValueError("Photon or atom inventory exceeds the supported audit range")

    directions, weights = _angles(96, None, None)
    ions = np.zeros_like(capacity)
    unresolved = np.zeros(1, dtype=np.longdouble)
    escaped = np.zeros(96, dtype=np.float64)
    crossings = ctypes.c_int(0)
    library, identity = _library()
    started = time.monotonic()
    status = library.pc_packed_reference(side, threads, source.ctypes.data, weights.ctypes.data,
                                         capacity.ctypes.data, directions.ctypes.data, opacity,
                                         TOLERANCE, ions.ctypes.data, unresolved.ctypes.data,
                                         escaped.ctypes.data, ctypes.byref(crossings))
    elapsed = time.monotonic() - started
    if status != 0:
        raise RuntimeError(f"Packed characteristic transport failed with status {status}")
    absorbed = np.sum(ions, dtype=np.longdouble)
    outflow = np.sum(escaped, dtype=np.longdouble)
    residual = abs(prescribed - absorbed - unresolved[0] - outflow)/(prescribed or 1.)
    if (not np.isfinite(ions).all() or not np.isfinite(residual) or residual > 1.e-10
            or np.any(ions < 0) or np.any(ions > capacity)):
        raise RuntimeError("Packed reference failed its photon or cell bound audit")
    audit = dict(complete=True, backend="packed_reference", directions=96, exposure_steps=32,
                 boundary="source_periodic_cube", transport_mode="characteristic", threads=threads,
                 box_len_cMpc=float(box_len), redshift=float(redshift), grid_side=side,
                 sigma_cm2=float(sigma_cm2), nH_mean_comoving_cm3=float(nH_mean_comoving_cm3),
                 exhaustion_tolerance=TOLERANCE, sweeps=crossings.value, elapsed_seconds=elapsed,
                 emitted=float(prescribed), absorbed=float(absorbed), unresolved_photons=float(unresolved[0]),
                 escaped_photons=float(outflow), relative_photon_residual=float(residual),
                 kernel_sha256=identity.copy())
    return 1.-ions/capacity, audit


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("native", type=Path)
    cli.add_argument("output", type=Path)
    cli.add_argument("--box", type=float, required=True, help="comoving box side in Mpc")
    cli.add_argument("--redshift", type=float, required=True)
    cli.add_argument("--threads", type=int, default=1)
    cli.add_argument("--nH-comoving-cm3", dest="nH", type=float, default=CAMPAIGN_NH)
    cli.add_argument("--sigma-cm2", type=float, default=CAMPAIGN_SIGMA)
    args = cli.parse_args()
    if args.native.resolve() == args.output.resolve():
        cli.error("Choose a distinct output path for the paired archive")
    with np.load(args.native, allow_pickle=False) as native:
        fields = {key: native[key] for key in ("x", "s", "c") if key in native}
    if not {"s", "c"} <= fields.keys():
        cli.error("Native input must contain s and c")
    if "x" in fields and fields["x"].shape != fields["c"].shape:
        cli.error("Native ES x and c must use the same grid")
    fields["t"], audit = solve(fields["s"], fields["c"], box_len=args.box, redshift=args.redshift,
                               threads=args.threads, nH_mean_comoving_cm3=args.nH, sigma_cm2=args.sigma_cm2)
    with args.native.open("rb") as source:
        audit["native_sha256"] = hashlib.file_digest(source, "sha256").hexdigest()
    fields["audit"] = json.dumps(audit, sort_keys=True, allow_nan=False)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=args.output.parent, delete=False) as staged:
        temp = Path(staged.name)
    try:
        with temp.open("wb") as out:
            np.savez(out, **fields)
        os.replace(temp, args.output)
    finally:
        temp.unlink(missing_ok=True)
    print(fields["audit"])


if __name__ == "__main__":
    main()
