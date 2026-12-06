"""Evaluate the opaque interaction on packed, source-indexed angular rays."""
import ctypes
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np
from research.pc_analytic.solver import _angles


@lru_cache(maxsize=2)
def compile_kernel(source, knot_values=()):
    with tempfile.TemporaryDirectory() as tmp:
        lib = Path(tmp)/"packed.so"
        flags=[]
        if knot_values:
            if len(knot_values)!=17 or not np.isfinite(knot_values).all():
                raise ValueError("Expected 17 finite response values")
            header=Path(tmp)/"weights.hpp"
            numbers=", ".join(float(v).hex() for v in knot_values)
            header.write_text("constexpr double opacity_response[17]={"+numbers+"};\n")
            flags=["-include",str(header)]
        subprocess.run([os.environ.get("CXX", "g++"), *flags, "-O3", "-std=c++17", "-fopenmp",
                        "-shared", "-fPIC", str(source), "-o", str(lib)], check=True)
        kernel = ctypes.CDLL(str(lib))
    ptr = ctypes.c_void_p
    kernel.pc_packed_reference.argtypes = ([ctypes.c_int]*2 + [ptr]*4 + [ctypes.c_double]*2
                                            + [ptr]*4)
    kernel.pc_packed_reference.restype = ctypes.c_int
    return kernel


def propagate(source, capacity, kernel, *, opacity=1., threads, audit=None, inventory=None):
    """Return xHI, reserve and signed ledger.

    The audit exposes the escape and unprocessed photon counters. An optional
    inventory dictionary receives the ionized-atom grid from this traversal.
    """
    if type(threads) is not int or not 1 <= threads <= 32:
        raise ValueError("Use one to 32 threads")
    s,c=(np.ascontiguousarray(a, dtype=np.float64) for a in (source,capacity))
    if (s.shape!=c.shape or c.ndim!=3 or len(set(c.shape))!=1 or len(c) not in (8,16,32,64,128)
            or not np.isfinite(s).all() or not np.isfinite(c).all() or s.min()<0. or c.min()<=0.
            or not np.isfinite(opacity) or opacity<=0.):
        raise ValueError("Invalid photon source, absorber capacity, or chord opacity")
    direction,w=_angles(96,None,None)
    absorbed=np.zeros_like(c)
    retained=np.zeros(1,dtype=np.longdouble)
    escaped=np.zeros(96,dtype=np.float64)
    events=ctypes.c_int(0)
    rc=kernel.pc_packed_reference(len(c), threads,s.ctypes.data,w.ctypes.data,c.ctypes.data,
                                  direction.ctypes.data, opacity,1.e-7,absorbed.ctypes.data,
                                  retained.ctypes.data,escaped.ctypes.data,ctypes.byref(events))
    emitted=np.sum(s,dtype=np.longdouble)
    reserve=retained[0]+np.sum(escaped,dtype=np.longdouble)
    signed=(emitted-np.sum(absorbed,dtype=np.longdouble)-reserve)/(emitted or 1.)
    if rc or not np.isfinite(signed) or abs(signed)>1.e-10 or np.any(absorbed<0.) or np.any(absorbed>c):
        raise ValueError(f"Packed propagation returned code {rc}, residual {signed}")
    if audit is not None:
        if (not np.isfinite(retained[0]) or retained[0] < 0.
                or not np.isfinite(escaped).all() or np.any(escaped < 0.)):
            raise ValueError("Invalid unprocessed or escaped photon count")
        audit.update(unprocessed=float(retained[0]), escaped=float(np.sum(escaped, dtype=np.longdouble)),
                     crossings=events.value)
    if inventory is not None:
        inventory["absorbed"] = absorbed
    # Report the same stored observable as the finite teacher. Rounding the
    # ionized fraction before taking its complement matters near saturation.
    return 1.-absorbed/c, float(reserve), float(signed)


def features(source,capacity,threads):
    kernel=compile_kernel(Path(__file__).with_suffix(".cpp"))
    return propagate(source,capacity,kernel,threads=threads)
