"""Final neutral-field readout from native angular opening times."""
import ctypes
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import tempfile
import numpy as np
from .transport import _geometry


@lru_cache(maxsize=1)
def _kernel():
    with tempfile.TemporaryDirectory(prefix="pc_sparse_") as tmp:
        lib=Path(tmp)/"query.so"
        subprocess.run([os.environ.get("CXX","g++"),"-std=c++17","-O3","-fopenmp","-shared","-fPIC",
                        str(Path(__file__).with_name("sparse_readout.cpp")),"-o",str(lib)],check=True,timeout=120)
        k=ctypes.CDLL(str(lib)).sparse_readout
    k.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*9
    k.restype=ctypes.c_int
    return k


@lru_cache(maxsize=4)
def lattice(n):
    starts,offsets,_,weights=_geometry(n)
    # Measure the period from a longer path so even the smallest supported
    # boxes include at least two repeats of every crossing sequence.
    long_starts,long_offsets,_,_=_geometry(32)
    periods=[]
    for d in range(96):
        steps=np.diff(long_offsets[long_starts[d]:long_starts[d+1]],axis=0)
        p=next(i for i in range(1,9) if np.array_equal(steps[i:],steps[:-i]))
        if starts[d+1]-starts[d]<=p:
            # Complete the first period without changing the simulation horizon.
            raise ValueError("Use at least 16 cells for the receiver-centred readout")
        periods.append(p)
    return starts,offsets,np.asarray(periods,dtype=np.int32),weights


def describe(source,capacity,onset,*,threshold=.93,threads=2):
    s,c,t=(np.ascontiguousarray(a,dtype=float) for a in (source,capacity,onset))
    if (s.shape!=c.shape or s.shape!=t.shape or s.ndim!=3 or len(set(s.shape))!=1
            or not 16<=len(s)<=128 or not np.isfinite(s).all() or not np.isfinite(t).all()
            or not np.isfinite(c).all() or c.min()<=0 or s.min()<0 or t.min()<0 or t.max()>1
            or not 0.<=threshold<=1. or type(threads) is not int or not 1<=threads<=32):
        raise ValueError("Invalid native cubes, threshold, or thread count")
    mask=np.asarray(t>=threshold,dtype=np.uint8)
    start,off,periods,weights=lattice(len(c))
    out=np.zeros((*c.shape,6))
    rc=_kernel()(len(c),threads,*[a.ctypes.data for a in (start,off,periods,weights,s,c,t,mask,out)])
    if rc:
        raise RuntimeError(f"Receiver-centred pooling failed with status {rc}")
    return np.maximum(0.,1.-s/c-out[...,0]-out[...,1])*mask, out


def refine(source,capacity,onset,*,depth=2,threshold=.93,threads=2):
    """Refine a fixed number of native late-opening site layers by local dose balance.

    The support is chosen once from the native opening-time initializer. Each
    update uses a frozen upstream threshold and the slope of its incident dose.
    """
    if type(depth) is not int or not 1<=depth<=32:
        raise ValueError("Use one to 32 receiver readout layers")
    t=np.array(onset,dtype=float,copy=True)
    load=np.asarray(source)/capacity
    for layer in range(depth):
        p,q=describe(source,capacity,t,threshold=threshold,threads=threads)
        if layer+1<depth:
            active=t>=threshold
            slope=load+q[...,4]
            prior=load*t+q[...,5]
            delta=np.divide(1.-prior,slope,out=np.zeros_like(t),where=slope>0.)
            t[active]=np.where(p[active]>0.,1.,np.clip(t[active]+delta[active],0.,1.))
    return p,q,t
