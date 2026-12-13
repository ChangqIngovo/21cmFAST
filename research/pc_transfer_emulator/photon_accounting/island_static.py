"""Static, dose-independent spatial weights and a continuous field proposal."""

import ctypes
import os
import shlex
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np

from research.pc_analytic_emulator.exposure_features import _offsets


@lru_cache(maxsize=1)
def _compile():
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "static.so"
        subprocess.run(
            [
                *shlex.split(os.environ.get("CXX") or "g++"),
                "-std=c++17",
                "-O3",
                "-march=native",
                "-ffp-contract=off",
                "-shared",
                "-fPIC",
                "-fopenmp",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                str(out),
            ],
            check=True,
        )
        fn = ctypes.CDLL(str(out)).static_features
        fn.restype = ctypes.c_int
        fn.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 9
        return fn


def encode(
    source: np.ndarray,
    capacity: np.ndarray,
    *,
    threads: int = 1,
    order: int = 96,
    periods: int = 1,
    layers: int = 48,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Encode a source field with fixed global max filters on a periodic cube.

    Parameters
    ----------
    source, capacity : ndarray
        Photon and atom counts on the same power-of-two periodic cube.
    threads : int
        Available threads. The kernel uses at most 16.
    order, periods : int
        Angular directions and number of periods in the spatial stencil.
    layers : int
        Maximum iterations before returning a diagnostic estimate.

    Returns
    -------
    tuple
        Normalized onsets, eight spatial moments and mean changes by layer.
    """
    if any(np.asarray(a).dtype.kind not in "fiu" for a in (source, capacity)):
        raise ValueError("Expected real-valued fields")
    s, c = (np.asarray(a, dtype=np.float64) for a in (source, capacity))
    n = c.shape[0] if c.ndim == 3 else 0
    if (
        s.shape != c.shape
        or c.shape != (n,) * 3
        or n not in (8, 16, 32, 64, 128)
        or any(type(v) is not int for v in (threads, order, periods, layers))
        or periods not in (1, 8)
        or order not in (96, 384, 1536)
        or not 1 <= threads <= 32
        or not 1 <= layers <= 96
        or not np.isfinite(s).all()
        or not np.isfinite(c).all()
        or s.min() < 0
        or c.min() <= 0
    ):
        raise ValueError("Invalid static field or geometry")
    b, o, w = _offsets(n * periods, order)
    offsets = np.ascontiguousarray(o % n, np.int32)
    norms = c.mean()
    d = np.ascontiguousarray(c / norms, np.float32)
    p = np.ascontiguousarray(s / norms, np.float32)
    if not np.isfinite(p).all() or not np.isfinite(d).all() or d.min() <= 0:
        raise ValueError("Unrepresentable source or capacity")
    t = np.empty_like(p)
    stats = np.empty((8, n, n, n), np.float32)
    history = np.zeros(layers)
    cut = np.diff(b).max()
    spans = np.array(
        [1, 3, 5, 8, 11, 15, 19, 23, 29, 36, 45, 60, 76, 98] + [int(b[-1])] * layers,
        np.int32,
    )[:layers].copy()
    spans[spans >= cut] = b[-1]
    args = spans, b, offsets, w, d, p, t, stats, history
    used = _compile()(
        n, order, min(16, threads), layers, *[a.ctypes.data for a in args]
    )
    if used <= 0 or not np.isfinite(stats).all() or not np.isfinite(t).all():
        raise RuntimeError("Invalid spatial descriptors")
    return t, stats, history[:used]
