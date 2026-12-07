"""Sufficient native-only saturation certificate for the fixed causal opaque model."""
import ctypes
from functools import lru_cache
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
import time

import numpy as np
from scipy.ndimage import maximum_filter
from research.pc_transfer_emulator import transport


class Node(ctypes.Structure):
    _fields_=[(v,ctypes.c_int) for v in ("x","y","z","parent","end")]+[("weight",ctypes.c_double)]


@lru_cache(maxsize=24)
def _tree(n,depth):
    starts,offsets,ranks,weights=transport._geometry(n)
    origin=starts[:-1]
    nonorigin=np.ones(len(ranks),bool)
    nonorigin[origin]=False
    # The origins are processed first. Even before the last origin group,
    # a fixed positive fraction of all newborn photons is still unprocessed.
    last=ranks[origin].max()
    if (last>=ranks[nonorigin].min() or weights[ranks[origin]==last].sum() < 1.e-4
            or abs(float(weights.sum())-1)>1.e-12 or not np.all(weights>0)):
        raise ValueError("Unsupported direction weights or source-event geometry")
    root={}
    for d in range(96):
        ray=offsets[starts[d]:starts[d+1]]
        for j in range(1,min(depth+1,len(ray))):
            children=root
            for relative in ray[:j][::-1]-ray[j]:
                key=tuple(map(int,relative))
                leaf=children.setdefault(key,[0.,{}])
                children=leaf[1]
            leaf[0]+=weights[d]
    nodes=[]
    def walk(children,parent):
        for xyz,(weight,extra) in sorted(children.items()):
            index=len(nodes)
            nodes.append(Node(*xyz,parent,0,weight))
            walk(extra,index)
            nodes[index].end=len(nodes)
    walk(root,-1)
    return (Node*len(nodes))(*nodes)


@lru_cache(maxsize=1)
def _kernel():
    with TemporaryDirectory() as folder:
        path=Path(folder)/"cert.so"
        source=Path(__file__).with_suffix(".cpp")
        subprocess.run([os.environ.get("CXX","g++"),"-std=c++17","-O3","-ffp-contract=off","-fopenmp",
                        "-shared","-fPIC",str(source),"-o",str(path)],check=True)
        fn=ctypes.CDLL(str(path)).saturate
    p=ctypes.c_void_p
    fn.argtypes=[ctypes.c_int]*4+[ctypes.POINTER(Node),p,p,ctypes.c_double,p,p,ctypes.c_int,p]
    fn.restype=ctypes.c_int
    return fn


def certify(source,capacity,*,threads=2):
    """Return completion bounds and a report. A failed proof is an abstention."""
    s,c=(np.ascontiguousarray(v,dtype=float) for v in (source,capacity))
    n=len(c)
    if (c.ndim!=3 or c.shape!=(n,)*3 or s.shape!=c.shape or n not in (8,16,32,64,128)
            or not np.isfinite(s).all() or not np.isfinite(c).all() or s.min()<0 or c.min()<=0
            or type(threads) is not int or not 1<=threads<=32):
        raise ValueError("Expected physical native model inputs")
    emitted=np.sum(s,dtype=np.longdouble)
    atoms=np.sum(c,dtype=np.longdouble)
    retired=float(1.001e-7*min(emitted,atoms)+2.e-9*emitted)
    if not np.isfinite(retired) or max(emitted,atoms)>np.finfo(float).max/1.e6:
        raise ValueError("Input dynamic range exceeds the certificate")
    u=np.full(c.shape,33,dtype=np.uint8)
    if emitted<atoms:
        return u,dict(certified=False,remaining=int(c.size),reason="insufficient_input_photons",stages=[])
    # Every origin group must deposit before physical retirement is possible.
    # Its last group still carries >1e-4 of emitted photons; the retirement
    # threshold is <=1e-7 of the batch's emitted photons.
    _tree(n,1)
    emitting=s>1.e-31
    u[emitting]=np.clip(np.ceil(32*c[emitting]*(1.+1.e-6)/(s[emitting]*(1.-1.e-5))),1,33).astype(np.uint8)
    data=[]
    start=time.monotonic()
    remaining=int(np.count_nonzero(u>32))
    def stage(depth,passes,freeze,mask=None):
        nonlocal remaining
        table=_tree(n,depth)
        counts=np.zeros((passes,2),dtype=np.int32)
        k=_kernel()(n,passes,threads,len(table),table,s.ctypes.data,c.ctypes.data,retired,u.ctypes.data,
                    counts.ctypes.data,freeze,None if mask is None else mask.ctypes.data)
        if not 1<=k<=passes:
            raise RuntimeError(f"Invalid certificate kernel status {k}")
        remaining=int(np.count_nonzero(u>32))
        if remaining!=counts[k-1,0]:
            raise RuntimeError("Certificate inventory mismatch")
        data.append(dict(depth=depth,passes=k,frozen_through_batch=freeze,remaining=remaining,
                         seconds=time.monotonic()-start))
    for depth,passes,freeze in ((1,8,6),(2,5,6),(4,6,10),(8,5,14)):
        if remaining:stage(depth,passes,freeze)
    if remaining<=100000:
        for depth in (12,16,32,64,110):
            if remaining:stage(depth,5,32)
    if remaining<=10000:
        for radius,depth,freeze in ((4,12,10),(6,16,6),(9,24,4),(12,32,4)):
            if not remaining:break
            area=maximum_filter((u>32).astype(np.uint8),size=2*radius+1,mode="wrap")
            stage(depth,6,freeze,area)
            for reach in (32,110):
                if remaining:stage(reach,3,32)
    return u,dict(certified=remaining==0,remaining=remaining,retirement_upper=retired,
                  maximum_bound=int(u.max()),seconds=time.monotonic()-start,stages=data)


def prediction(source,capacity,z,box,model,*,threads=2):
    """Return the frozen model field and independent reserve only on certified cubes."""
    from research.pc_analytic_emulator.late_candidate import local_bound
    from research.pc_transfer_emulator import source_limited
    if source_limited.predict(source,capacity,z,box_len=box) is not None:
        raise ValueError("Use the first, source-limited branch on these inputs")
    upper,report=certify(source,capacity,threads=threads)
    if not report["certified"]:
        return None,report,upper
    front=np.zeros_like(capacity,dtype=float)
    y,reserve=transport.readout(model,front,source,capacity,z,local_bound(source,capacity,z,box),box_len=box)
    if np.any(y!=0.) or not np.isfinite(reserve):
        raise RuntimeError("Learned readout changed the proven zero field")
    return (y,reserve),report,upper
