"""Construct native C²-Ray source lists directly from the frozen L256 coevals.

This independent path consumes only raw s and c, the seed 107031 budget
audit and the native cosmology. Each ASCII grid has explicit one-based xyz
indices. The physical model remains the matched cumulative-budget experiment.
"""

from __future__ import annotations

import csv
import hashlib
import json
import math
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
AUDIT = ROOT / "budget_match/results_l256/budget_audit.csv"
AUDIT_SHA = "65c9ef513701eca45932db0a5bb0d96c49e977bb6ff08fd574c22072c0d1a8b6"
TEMPLATE = ROOT / "native_replay/native_template.json"
TEMPLATE_SHA = "7c93405fa21ba7a8f4f5555a6c34c5eb07f44744f26ce8300d5cc9546cfe7740"

NATIVE = 128
N = 16
ARMS = ("falling", "rising")
# Constants.c cgs units and the frozen 21cmFAST Hubble convention.
G, M_PROTON, MPC = 6.6743e-8, 1.67262192369e-24, 3.08567758e24
LENGTH = 256.0 * MPC
START = 20.5


def _verify(path, digest):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != digest:
            raise ValueError(f"Unrecognized input archive {path}")


def _audit():
    _verify(AUDIT, AUDIT_SHA)
    with AUDIT.open(newline="") as f:
        rows = {
            (float(r["z"]), r["case"]): r
            for r in csv.DictReader(f)
            if int(r["seed"]) == 107031
        }
    epochs = sorted((z for z, k in rows if k == "original_flat"), reverse=True)
    if len(epochs) != 48 or epochs[0] != 20 or epochs[-1] != 3 or 8 not in epochs:
        raise ValueError("Incomplete L256 redshift sampling")
    return epochs, rows


def _block_sums(a):
    """Sum disjoint 8-grid segments successively in z, y, then x."""
    cuts = np.arange(0, NATIVE, NATIVE // N)
    for axis in (2, 1, 0):
        a = np.add.reduceat(a, cuts, axis=axis, dtype=np.float64)
    return a


def _raw(matched, arm, z, row):
    path = matched / "native" / f"fid_{arm}" / "seed107031" / f"z{z:g}" / "native.npz"
    _verify(path, row["native_sha256"])
    with np.load(path, allow_pickle=False) as archive:
        s = archive["s"]
        c = archive["c"] if z == 8 else None
    if (
        s.shape != (NATIVE,) * 3
        or s.dtype != np.dtype("<f4")
        or not np.isfinite(s).all()
        or np.any(s < 0)
        or hashlib.sha256(np.ascontiguousarray(s)).hexdigest() != row["source_sha256"]
    ):
        raise ValueError(f"Invalid escaped inventory at {path}")
    if c is not None and (
        c.shape != s.shape
        or c.dtype != np.dtype("<f8")
        or not np.isfinite(c).all()
        or np.any(c <= 0)
    ):
        raise ValueError(f"Invalid frozen gas field at {path}")
    return _block_sums(s), c


def _clock(epochs, h0, omega_m):
    """Evaluate elapsed seconds and half-time redshifts analytically."""
    # The matched clock integrates flat matter + Lambda. Evaluate both
    # endpoints in extended precision before differencing short late steps.
    om = np.longdouble(omega_m)
    ol = 1 - om
    ratio = np.sqrt(ol / om)
    u = np.arcsinh(ratio / (1 + np.array([START, *epochs], dtype=np.longdouble)) ** 1.5)
    seconds = np.diff(u) * 2 / (3 * h0 * np.sqrt(ol))
    mid = np.cbrt((ratio / np.sinh((u[:-1] + u[1:]) / 2)) ** 2) - 1
    return seconds.astype(float), mid.astype(float)


def _rates(inventory, targets, epochs, cosmo, duration, nuclei):
    # Only the relative spatial contributions of endpoint rates enter.
    # H0, t_STAR, the trapezoid factor and the block volume cancel.
    a = 1 + np.asarray(epochs, dtype=np.float32).astype(float)
    expansion = np.sqrt(1 - cosmo["OMm"] + a**3 * (cosmo["OMm"] + a * cosmo["OMr"]))
    weight = inventory * expansion[:, None]
    weight[1:] = weight[1:] + weight[:-1]
    total = weight.sum(axis=1)
    photons = np.diff(targets, prepend=0.0) * (nuclei * LENGTH**3)
    if np.any(photons < 0) or np.any(total <= 0):
        raise ValueError("Decreasing cumulative budget or missing sources")
    rates = (weight / total[:, None]) * (photons / duration)[:, None]
    if not np.isfinite(rates).all() or np.any(rates < 0):
        raise ValueError("Nonphysical source rates")
    return rates


def _write(folder, epochs, duration, mid, gas, xyz, rates):
    folder.mkdir()
    with (folder / "history.dat").open("x") as f:
        print(N, len(epochs), len(xyz), file=f)
        print(START, LENGTH / (1 + START), 100, 1e-6, 1e-6, 1e-12, file=f)
        np.savetxt(
            f, np.column_stack((duration, mid, LENGTH / (1 + mid), epochs)), fmt="%.17g"
        )
    grid = np.indices((N, N, N)).reshape(3, -1).T + 1
    fmt = "%d %d %d %.17g"
    for j, redshift in enumerate([START, *mid]):
        density = gas.ravel() * (1 + redshift) ** 3
        np.savetxt(
            folder / f"gas{j:03d}.dat", np.column_stack((grid, density)), fmt=fmt
        )
    for j, rate in enumerate(rates, 1):
        sub = folder / f"s{j:03d}"
        sub.mkdir()
        with (sub / "test_sources.dat").open("x") as f:
            print(len(xyz), file=f)
            np.savetxt(f, np.column_stack((xyz, rate)), fmt=fmt)


def generate(matched: Path, output: Path) -> dict:
    """Write a fresh pair of physical input histories and return build parameters."""
    _verify(TEMPLATE, TEMPLATE_SHA)
    cosmo = json.loads(TEMPLATE.read_text())["cosmo_params"]
    h0 = cosmo["hlittle"] * 3.2407e-18
    rho = 3 * h0**2 * cosmo["OMb"] / (8 * math.pi * G)
    hydrogen = rho * (1 - cosmo["Y_He"]) / M_PROTON
    helium = rho * cosmo["Y_He"] / (4 * M_PROTON)
    nuclei = hydrogen + helium
    epochs, rows = _audit()
    targets = np.array([float(rows[z, "original_flat"]["mean_source"]) for z in epochs])
    duration, mid = _clock(epochs, h0, cosmo["OMm"])
    output = Path(output)
    output.mkdir(parents=True, exist_ok=False)
    shared_gas = None
    for arm in ARMS:
        boxes = []
        for z, target in zip(epochs, targets, strict=True):
            row = rows[z, "matched_" + arm]
            summed, density = _raw(Path(matched), arm, z, row)
            mean = summed.sum() / NATIVE**3
            if not math.isclose(mean, target, rel_tol=1e-6) or not math.isclose(
                mean, float(row["mean_source"]), rel_tol=2e-12
            ):
                raise ValueError(f"Source budget mismatch at {arm} z={z}")
            boxes.append(summed.ravel())
            if z == 8:
                if shared_gas is not None and not np.array_equal(shared_gas, density):
                    raise ValueError("Mismatched z=8 density grids")
                shared_gas = density
        gas = _block_sums(shared_gas) * (nuclei / (NATIVE // N) ** 3)
        inventory = np.stack(boxes)
        sites = np.flatnonzero(inventory.any(axis=0))
        xyz = np.column_stack(np.unravel_index(sites, (N, N, N))) + 1
        rates = _rates(inventory[:, sites], targets, epochs, cosmo, duration, nuclei)
        _write(output / arm, epochs, duration, mid, gas, xyz, rates)
    return {
        "dimension": N,
        "helium_number_fraction": helium / nuclei,
        "omega_m": cosmo["OMm"],
        "omega_b": cosmo["OMb"],
        "h": cosmo["hlittle"],
    }
