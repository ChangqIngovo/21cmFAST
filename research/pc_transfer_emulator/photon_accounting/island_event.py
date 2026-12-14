"""Single-activation angular features for the 8L neutral-island emulator.

This compressed forward model updates each site's membership at most once.
Pre-activation leakage and the final optically thin tail are approximate.
It uses 32 exposure bins and defaults to z=6.5 and 2 cMpc grids. The NN and projection
operate separately. No teacher or saved trajectory is an input.
"""

import ctypes
import os
import shlex
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from . import island_ordered as ordered
from . import island_priority as priority


@lru_cache(maxsize=1)
def _compile():
    with tempfile.TemporaryDirectory(prefix="pc_event_") as root:
        library = Path(root) / "event.so"
        subprocess.run(
            [
                *shlex.split(os.environ.get("CXX") or "g++"),
                "-std=c++17",
                "-O3",
                "-march=native",
                "-ffp-contract=off",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                str(library),
            ],
            check=True,
            timeout=120,
        )
        kernel = ctypes.CDLL(str(library)).activation_v3
        kernel.argtypes = (
            [ctypes.c_int] * 3 + [ctypes.c_double] * 2 + [ctypes.c_void_p] * 9
        )
        kernel.restype = ctypes.c_int
        return kernel


def encode(
    source: np.ndarray,
    capacity: np.ndarray,
    *,
    min_fraction: float = 0.03,
    directions: int = 384,
    weak_limit: float | None = None,
    carry: bool = False,
    freeze_incoming: bool = False,
    leakage: str = "asymptotic",
    resolve_all: bool = False,
    redshift: float = 6.5,
    box_len: float | None = None,
) -> tuple:
    """Return an unprojected neutral field and independent prefix ledger.

    Parameters
    ----------
    source, capacity : ndarray
        Total local emitted photons and available hydrogen atoms.
    min_fraction : float
        Sources at or below this fraction of local capacity absorb locally.
        Zero retains all positive emitters.
    directions : int
        Number of angular bins, 96 or 384.
    weak_limit : float, optional
        For a 384-direction base, transport active emitters at or below
        this source/capacity ratio with 96 directions on the same graph.
        The default retains a uniform angular order.
    carry : bool
        Allow opaque deferred links to pay a bounded balance at the next dose.
        This also freezes the pre-exposure rate and neutral column.
    freeze_incoming : bool
        Apply the prior leakage law only to links present at interval start.
    leakage : str
        Use asymptotic, finite-fluence ("finite") or disabled ("none")
        leakage before activation.
    resolve_all : bool
        Resolve every illuminated pending site in the final exposure.
    redshift, box_len : float
        Coeval redshift and comoving box side in cMpc. The default side
        gives 2 cMpc cells. Optical depth scales with (1+z)^2 times cell size.
    """
    ordered._check_coeval(redshift, box_len)
    s, c = ordered._inputs(source, capacity)
    if type(directions) is not int or directions not in (96, 384):
        raise ValueError("Expected 96 or 384 directions")
    if not ordered._scalar(min_fraction) or not 0 <= min_fraction < 1:
        raise ValueError("Invalid donor cutoff")
    if weak_limit is not None and (
        directions != 384
        or not ordered._scalar(weak_limit)
        or weak_limit <= min_fraction
    ):
        raise ValueError("Invalid weak source limit or base quadrature")
    if (
        type(carry) is not bool
        or type(resolve_all) is not bool
        or type(freeze_incoming) is not bool
        or leakage not in ("asymptotic", "finite", "none")
    ):
        raise ValueError("Invalid activation closure")
    closure = (
        int(carry)
        + 2 * int(resolve_all)
        + 16 * int(freeze_incoming or carry)
        + {"asymptotic": 0, "finite": 4, "none": 8}[leakage]
    )
    norm = c.mean()
    d = np.ascontiguousarray(c / norm)
    p = np.ascontiguousarray(s / norm)
    if d.min() <= 0 or not all(np.isfinite(a).all() for a in (d, p)):
        raise ValueError("Invalid normalized input")
    starts, shifts, weights, ranks, tau = priority._geometry(
        len(c), directions, include_weak=weak_limit is not None
    )
    # Geometry is cached at the training opacity. Never rescale it in place.
    cell_size = 2.0 if box_len is None else float(box_len) / len(c)
    scale = ((1 + float(redshift)) / 7.5) ** 2 * (cell_size / 2.0)
    if scale != 1.0:
        tau = tau * scale
        if not np.isfinite(tau).all() or tau.min() <= 0:
            raise ValueError("Invalid coeval optical depth")
    info = np.zeros(16)
    x = np.empty_like(d)
    args = starts, shifts, weights, ranks, p, d, x, info, tau
    status = _compile()(
        len(c),
        len(weights),
        closure,
        float(min_fraction),
        float(weak_limit or 0.0),
        *[a.ctypes.data for a in args],
    )
    if status or not (np.isfinite(x).all() and np.isfinite(info).all()):
        raise RuntimeError(f"Activation graph failed with status {status}")
    if x.min() < -1e-12 or x.max() > 1 + 1e-12:
        raise ArithmeticError("Activation field outside [0,1]")
    np.clip(x, 0, 1, out=x)
    defect = float(np.mean(p - d * (1 - x), dtype=np.longdouble) - info[0])
    if (
        abs(defect) > 1e-11 * max(1, float(p.mean()))
        or info[0] < 0
        or max(info[1], info[9]) > 1e-10
    ):
        raise ArithmeticError(
            f"Raw activation imbalance {defect}, unspent {info[1]}, overdraw {info[9]}"
        )
    return x, {
        "exit_per_H": float(info[0]),
        "carry": carry,
        "continuous": carry,
        "freeze_incoming": freeze_incoming or carry,
        "leakage": leakage,
        "resolve_all": resolve_all,
        "carry_sites": int(info[13]),
        "carry_per_H": float(info[14]),
        "max_next_fraction": float(info[15]),
        "raw_defect_per_H": defect,
        "max_unspent": float(info[1]),
        "max_overdraw": float(info[9]),
        "activated": int(info[2]),
        "late_activated": int(info[3]),
        "rank_events": int(info[4]),
        "visits": int(info[5]),
        "pending_visits": int(info[6]),
        "pool_pages": int(info[7]),
        "pool_limit": int(info[8]),
        "donors_96": int(info[10]),
        "donors_384": int(info[11]),
        "potential_links": int(96 * info[10] + 384 * info[11]),
        "photon_fraction_96": float(info[12] / p.sum()) if info[12] else 0.0,
    }
