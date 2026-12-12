"""Bounded-memory OpenMP exposure features for one dose on a periodic grid."""

import ctypes
import os
import shlex
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from .island_exposure import _stencils


@lru_cache(maxsize=1)
def _kernel():
    with tempfile.TemporaryDirectory(prefix="island_stream_") as folder:
        output = Path(folder) / "stream.so"
        subprocess.run(
            [
                *shlex.split(os.environ.get("CXX") or "g++"),
                "-std=c++17",
                "-O3",
                "-ffp-contract=off",
                "-fopenmp",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                str(output),
            ],
            check=True,
        )
        fn = ctypes.CDLL(str(output)).exposure_at
        fn.argtypes = [ctypes.c_int] * 5 + [ctypes.c_double] + [ctypes.c_void_p] * 6
        fn.restype = ctypes.c_int
        return fn


def encode(
    p: np.ndarray,
    d: np.ndarray,
    e: float,
    *,
    threads: int = 1,
    order: int = 1536,
    length: int = 76,
    layers: int = 18,
) -> tuple[np.ndarray, np.ndarray]:
    """Return onset thresholds and six bands of collapsed moments at exposure e.

    Parameters
    ----------
    p, d : ndarray
        Nonnegative source and positive density cubes. Each is normalized
        by its own mean. Supported sides are 8, 16, 32, 64 and 128.
    e : float
        Exposure in [0, 140/128].
    threads : int
        Requested OpenMP team size, from 1 to 32.
    order : int
        Number of angular directions, 96, 384 or 1536.
    length : int
        Maximum stencil length in cells, from 1 to 128.
    layers : int
        Number of iterative threshold refinements, from 1 to 48.

    Returns
    -------
    thresholds : ndarray
        Activation thresholds of shape (n, n, n).
    blocks : ndarray
        Six distance bands of shape (6, n, n, n, 5), at exposure e.

    Notes
    -----
    The peak array footprint excludes input arrays and uses 46 float64
    values per cell plus stencils. At n=128 this is 736 MiB. Larger
    geometries require separate validation of the fitted readout.
    """
    p, d = np.asarray(p), np.asarray(d)
    n = d.shape[0] if d.ndim == 3 else 0
    if (
        n not in (8, 16, 32, 64, 128)
        or d.shape != (n, n, n)
        or p.shape != d.shape
        or p.dtype.kind not in "fiu"
        or d.dtype.kind not in "fiu"
        or any(type(x) is not int for x in (threads, order, length, layers))
        or order not in (96, 384, 1536)
        or not 1 <= length <= 128
        or not 1 <= layers <= 48
        or not 1 <= threads <= 32
        or not np.isfinite(p).all()
        or not np.isfinite(d).all()
        or np.min(d) <= 0
        or np.min(p) < 0
        or p.mean() <= 0
    ):
        raise ValueError("Invalid streaming exposure inputs")
    if (
        not np.isscalar(e)
        or np.asarray(e).dtype.kind not in "fiu"
        or not 0 <= e <= 140 / 128
    ):
        raise ValueError("Requested exposure is outside the encoder grid")
    density = np.ascontiguousarray(d / d.mean(), dtype=np.float64)
    unit = np.ascontiguousarray(p / p.mean(), dtype=np.float64)
    if not (
        np.isfinite(unit).all()
        and np.isfinite(density).all()
        and unit.max() > 0
        and density.min() > 0
    ):
        raise ValueError("Invalid normalized exposure inputs")
    offsets, weights = _stencils(n, order, length)
    thresholds = np.empty_like(density)
    blocks = np.zeros((6, n, n, n, 5), dtype=np.float64)
    arrays = (offsets, weights, density, unit, thresholds, blocks)
    status = _kernel()(
        n, length, order, layers, threads, e, *(a.ctypes.data for a in arrays)
    )
    if status or not np.isfinite(thresholds).all() or not np.isfinite(blocks).all():
        raise ValueError(f"Streaming exposure encoder failed (status={status})")
    return thresholds, blocks
