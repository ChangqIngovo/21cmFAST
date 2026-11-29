"""Deterministic OpenMP implementation of the native angular onset descriptors."""
import ctypes
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from research.pc_analytic_emulator.exposure_features import _offsets


@lru_cache(maxsize=1)
def _kernel():
    with tempfile.TemporaryDirectory(prefix="pc_native_angle_") as tmp:
        lib = Path(tmp) / "angle.so"
        subprocess.run([os.environ.get("CXX", "g++"), "-std=c++17", "-O3", "-fopenmp",
                        "-shared", "-fPIC", str(Path(__file__).with_name("native_angle.cpp")),
                        "-o", str(lib)], check=True, timeout=120)
        kernel = ctypes.CDLL(str(lib)).native_angles
    kernel.argtypes = [ctypes.c_int]*4 + [ctypes.c_void_p]*6 + [ctypes.c_double]*2 + [ctypes.c_void_p]*3
    kernel.restype = ctypes.c_int
    return kernel


def exposure_features(source, atoms, *, depth, gains=(1.,1.), onset=None, threads=None):
    """Return local load, near/far exposure per atom, onset and escaped exposure per atom."""
    if root := os.environ.get("PC_NEURAL_EXPOSURE_CACHE"):
        from .exposure_cache import cached
        if threads is not None and (type(threads) is not int or threads < 1):
            raise ValueError("A positive integer thread count is required")
        return cached(root, source, atoms, depth, gains, onset,
                      lambda: _calculate(source, atoms, depth, gains, onset, threads))
    return _calculate(source, atoms, depth, gains, onset, threads)


def _calculate(source, atoms, depth, gains, onset, threads):
    source, atoms = np.asarray(source), np.asarray(atoms)
    if (source.ndim != 3 or len(set(source.shape)) != 1 or source.shape != atoms.shape
            or not 8 <= len(source) <= 128 or np.iscomplexobj(source) or np.iscomplexobj(atoms)
            or not np.isfinite(source).all() or not np.isfinite(atoms).all()
            or np.min(source) < 0. or np.min(atoms) <= 0.):
        raise ValueError("Expected aligned physical native cubes between 8 and 128 cells per side")
    if (type(depth) is not int or not 1 <= depth <= 1024 or len(gains)!=2
            or not np.isfinite(gains).all() or min(gains)<=0.):
        raise ValueError("Invalid exposure depth or gains")
    if threads is None:
        threads = int(os.environ.get("OMP_NUM_THREADS", "1").split(",")[0])
    if type(threads) is not int or threads < 1:
        raise ValueError("A positive integer thread count is required")
    threads = min(threads, 32, len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else 32)
    norm = float(np.max(atoms))
    s = np.asarray(source/norm, dtype=np.float64, order="C")
    a = np.asarray(atoms/norm, dtype=np.float64, order="C")
    if not np.isfinite(s).all() or a.min()<=0.:
        raise ValueError("Native count dynamic range is too large")
    if onset is None:
        current = np.divide(a,s,out=np.ones_like(s),where=s>a)
    else:
        if np.shape(onset)!=s.shape or not np.isfinite(onset).all() or np.iscomplexobj(onset):
            raise ValueError("Invalid initial onset")
        current = np.array(np.clip(onset,0.,1.),dtype=np.float64,order="C",copy=True)
    near, far = np.empty_like(s), np.empty_like(s)
    tail = np.empty(1)
    starts, offsets, weights = _offsets(len(s),96)
    args = [v.ctypes.data for v in (starts,offsets,weights,s,a,current)]
    code = _kernel()(len(s),len(weights),depth,threads,*args,*gains,near.ctypes.data,far.ctypes.data,tail.ctypes.data)
    if code != 0:
        raise RuntimeError(f"Angular encoder failed with status {code}")
    return s/a, near/a, far/a, current, float(tail[0]/a.sum())


def exposure(source, capacity, *, depth=16, threads=None):
    """Compute the native descriptor with local-only onset and fixed 96-ray quadrature."""
    return exposure_features(source, capacity, depth=depth, threads=threads)
