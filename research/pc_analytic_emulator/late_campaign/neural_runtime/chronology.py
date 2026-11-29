"""Native angular features for a continuous high-neutral-fraction residual."""
import ctypes
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import tempfile

import numpy as np

from research.pc_analytic_emulator.exposure_features import _offsets
from research.pc_matched.rt import directions


@lru_cache(maxsize=1)
def _kernel():
    with tempfile.TemporaryDirectory(prefix="pc_arrival_rank_") as tmp:
        lib = Path(tmp)/"arrival.so"
        subprocess.run([os.environ.get("CXX","g++"), "-std=c++17", "-O3", "-fopenmp",
                        "-shared", "-fPIC", str(Path(__file__).with_name("arrival_ranks.cpp")),
                        "-o", str(lib)], check=True, timeout=120)
        func = ctypes.CDLL(str(lib)).arrival_ranks
    func.argtypes = [ctypes.c_int]*4 + [ctypes.c_void_p]*10
    func.restype = ctypes.c_int
    return func


@lru_cache(maxsize=8)
def _geometry(n):
    start, offsets, weights = _offsets(n,96)
    vectors, _ = directions(96)
    first = np.empty(len(vectors))
    distances = np.empty(len(offsets))
    for i, vector in enumerate(vectors):
        crossing = np.divide(.5,np.abs(vector),out=np.full(3,np.inf),where=vector!=0)
        spacing = 2.*crossing
        first[i] = crossing.min()
        for j in range(start[i],start[i+1]):
            update = crossing<=crossing.min()+1.e-10
            crossing[update] += spacing[update]
            distances[j] = crossing.min()
    values = np.unique(np.round(np.r_[first,distances],7))
    # Preserve short-lightpath groups exactly. On fine grids, merge the longest
    # groups in rank order to bound the CDF to at most 96 float32 values per cell.
    groups = np.arange(len(values),dtype=np.int32)
    if len(values)>96:
        tail = len(values)-48
        groups[48:] = 48+(np.arange(tail)*48//tail)
    to_bin = lambda a: np.ascontiguousarray(groups[np.searchsorted(values,np.round(a,7))])
    return start, offsets, weights, to_bin(first), to_bin(distances), int(groups[-1]+1)


def arrival_features(source, capacity, onset, indices, *, threads=None):
    """Return the analytic neutral estimate and eight local angular dose moments.

    This operator uses a 96-direction fixed source geometry and the 32 equal
    exposure steps of the finite teacher. Each output row corresponds to the
    supplied flattened grid index. All rays within the same travel-distance
    group share their fractional contribution to clearing an upstream cell.
    """
    s,c,t = (np.asarray(a) for a in (source,capacity,onset))
    idx = np.asarray(indices)
    if (s.ndim!=3 or len(set(s.shape))!=1 or not 8<=len(s)<=128 or
            c.shape!=s.shape or t.shape!=s.shape or
            any(np.iscomplexobj(a) or not np.isfinite(a).all() for a in (s,c,t)) or
            s.min()<0. or c.min()<=0. or t.min()<0. or t.max()>1. or
            idx.ndim!=1 or not np.issubdtype(idx.dtype,np.integer) or
            (idx.size and (idx.min()<0 or idx.max()>=s.size or np.any(idx[1:]<=idx[:-1])))):
        raise ValueError("Expected physical native cubic grids and sorted distinct cell indices")
    if threads is None:
        threads = int(os.environ.get("OMP_NUM_THREADS","1").split(",")[0])
    if type(threads) is not int or threads<1:
        raise ValueError("A positive integer thread count is required")
    threads = min(threads,32,len(os.sched_getaffinity(0)) if hasattr(os,"sched_getaffinity") else 32)
    idx = np.ascontiguousarray(idx,dtype=np.int32)
    if idx.size==0:
        return np.empty(0),np.empty((0,8))
    norm=float(c.max())
    s=np.ascontiguousarray(s/norm,dtype=np.float64)
    c=np.ascontiguousarray(c/norm,dtype=np.float64)
    t=np.ascontiguousarray(t,dtype=np.float64)
    if c.min()<=0. or not np.isfinite(s).all() or s.max()>np.finfo(np.float32).max/s.size:
        raise ValueError("Native dynamic range is too large for arrival histograms")
    start,offsets,weights,first,chord,bins=_geometry(len(s))
    features=np.zeros((idx.size,8))
    args=(idx,s,c,t,start,offsets,weights,first,chord,features)
    code=_kernel()(len(s),idx.size,bins,threads,*[v.ctypes.data for v in args])
    if code:
        raise RuntimeError(f"Angular arrival calculation failed with status {code}")
    base=1.-s.ravel()[idx]/c.ravel()[idx]-features[:,0]-features[:,1]
    return base,features
