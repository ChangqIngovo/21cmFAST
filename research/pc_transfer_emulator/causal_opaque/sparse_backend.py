"""Sparse single-worker evaluation of the opaque incident photon field."""
import ctypes
import os
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def _kernel():
    with tempfile.TemporaryDirectory() as temp:
        binary = Path(temp) / "sparse.so"
        subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O3", "-shared", "-fPIC",
                        str(Path(__file__).with_name("sparse.cpp")), "-o", str(binary)], check=True)
        kernel = ctypes.CDLL(str(binary)).sparse_opaque
    kernel.argtypes = [ctypes.c_int] * 2 + [ctypes.c_void_p] * 8
    kernel.restype = ctypes.c_int
    return kernel


def features(source, capacity):
    from .run import _events
    s, c = (np.ascontiguousarray(a, dtype=np.float64) for a in (source, capacity))
    if (c.ndim != 3 or s.shape != c.shape or len(set(c.shape)) != 1 or len(c) not in (8,16,32,64,128)
            or not np.isfinite(s).all() or not np.isfinite(c).all() or c.min() <= 0 or s.min() < 0):
        raise ValueError("Expected nonnegative source and positive capacity on a cubic grid")
    start, faces, weights = _events(len(c))
    ions = np.zeros_like(c)
    audit = np.zeros(3, dtype=np.float64)
    count = np.zeros(1, dtype=np.int32)
    arrays = start, faces, weights, s, c, ions, audit, count
    rc = _kernel()(len(c), len(start)-1, *(a.ctypes.data for a in arrays))
    if rc or not np.isfinite(audit).all() or abs(audit[2]) > 1.e-10 or np.any(ions < 0.) or np.any(ions > c):
        raise RuntimeError(f"Sparse opaque propagation returned {rc}, raw ledger {audit[2]}")
    return 1.-ions/c, float(audit[0]+audit[1]), float(audit[2])
