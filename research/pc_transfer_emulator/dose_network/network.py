"""Train and evaluate a bounded continuous correction to the angular dose estimate."""
import ctypes
from functools import lru_cache
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares

from research.pc_analytic_emulator.late_candidate import local_bound
from research.pc_analytic_emulator.late_campaign.neural_runtime.projection import project
from research.pc_transfer_emulator.transport import _geometry, _inventory
from research.pc_transfer_emulator import source_limited


@lru_cache(maxsize=1)
def kernel():
    with TemporaryDirectory() as directory:
        lib=Path(directory)/"angular.so"
        subprocess.run([os.environ.get("CXX","g++"),"-std=c++17","-O3","-fopenmp","-fPIC","-shared",
                        str(Path(__file__).with_name("angular.cpp")),"-o",str(lib)],check=True,timeout=120)
        op=ctypes.CDLL(str(lib)).angular_pool
    op.argtypes=[ctypes.c_int]*2+[ctypes.c_void_p]*8
    op.restype=ctypes.c_int
    return op


@lru_cache(maxsize=4)
def _stencils(n):
    starts,offsets,_,weights=_geometry(n)
    groups=np.searchsorted((.1,1.8,4.,9.,20.),np.linalg.norm(offsets,axis=1)).astype(np.int32)
    return starts,offsets,groups,weights


def _fields(source,capacity,z,box):
    s,c=(np.asarray(a,dtype=np.float64) for a in (source,capacity))
    if (s.ndim!=3 or s.shape!=c.shape or len(set(c.shape))!=1 or len(c) not in (16,32,64,128)
            or not np.isfinite(s).all() or not np.isfinite(c).all() or s.min()<0. or c.min()<=0.
            or not np.isfinite(z) or z<0. or not np.isfinite(box) or box<=0.):
        raise ValueError("Expected aligned, physical source and atom counts on a supported periodic cube")
    return s,c


def encode(source,capacity,z,*,box=256.,threads=1):
    """Run 32 shared dose layers with two angular feature updates per layer."""
    s,c=_fields(source,capacity,z,box)
    if type(threads) is not int or not 1<=threads<=32:
        raise ValueError("Use 1 to 32 OpenMP threads")
    direct=source_limited.predict(s,c,z,box_len=box)
    if direct is not None:
        return direct[0],True
    scale=c.mean()
    atoms=np.ascontiguousarray(c/scale,dtype=np.float32)
    dose=np.ascontiguousarray(s/scale/32.,dtype=np.float32)
    h=atoms.copy()
    channels=np.zeros((6,*c.shape),dtype=np.float32)
    channels[0]=dose
    geometry=_stencils(len(c))
    for _ in range(32):
        for _ in range(2):
            left=np.maximum(0.,h-(np.cumsum(channels,axis=0)-channels))
            gates=np.clip(1.-left/np.maximum(channels,1.e-16),0.,1.)
            channels=np.zeros_like(gates)
            args=(*geometry,dose,gates,h,channels)
            if kernel()(len(c),threads,*[a.ctypes.data for a in args]):
                raise MemoryError("Insufficient memory for the per-thread angular sums")
            channels[0]=dose
        h=np.maximum(0.,h-np.sum(channels,axis=0))
    return h.astype(np.float64)/atoms,False


def _descriptors(p,s,c,z,box):
    env=gaussian_filter(p,.9,mode="wrap")-p
    load=np.log1p(s/c)
    density=np.log(c/c.mean())
    X=np.stack((2.*p-1.,np.tanh(load),np.tanh(density),env),axis=-1)
    depth=1.7309929927226386*(1.+z)**2*box/len(c)*c/c.mean()
    scale=p*(1.-p)/np.sqrt(np.maximum(1.,depth))
    return X,scale


WIDTH=8
def _forward(X,weights):
    w,b,v=np.split(np.asarray(weights),[4*WIDTH,5*WIDTH])
    H=np.tanh(X@w.reshape(4,WIDTH)+b)
    return H,v


def fit_precomputed(samples,*,box,seed=7103):
    """Fit an eight-unit tanh correction and an independent snapshot-level mass head."""
    rng=np.random.default_rng(seed)
    data=[];y=[];scales=[];sample_weights=[];rows=[]
    for p,s,c,z,u,t in samples:
        s,c=_fields(s,c,z,box)
        p=np.minimum(p,u)
        X,a=_descriptors(p,s,c,z,box)
        t=np.asarray(t,dtype=np.float64)
        if (t.shape!=c.shape or not np.isfinite(t).all() or t.min()<0. or t.max()>1.):
            raise ValueError("Expected a bounded PC reference for each training field")
        r=t-p
        good=np.flatnonzero(a>1e-10)
        rows.append((X,a,r,c,p))
        if not good.size:continue
        # Per-snapshot weighting of the whole continuous field, including the high-neutral tail.
        w=1.+3.*p.ravel()[good]**8/max(.001,np.mean(p**8))
        ix=rng.choice(good,min(4096,good.size),replace=False,p=w/w.sum())
        data.append(X.reshape(-1,4)[ix]); y.append(r.ravel()[ix]); scales.append(a.ravel()[ix])
        sample_weights.append(np.full(len(ix),1./np.sqrt(len(ix))))
    if not data:raise ValueError("Training requires a nontrivial PC correction")
    X,target,a,w=map(np.concatenate,(data,y,scales,sample_weights))
    initial=np.r_[rng.normal(0,.7,(4,WIDTH)).ravel(),rng.normal(0,.3,WIDTH),np.zeros(WIDTH)]
    strength=.003
    def residual(theta):
        H,v=_forward(X,theta)
        return np.r_[w*(a*(H@v)-target), strength*(theta-initial)]
    def jac(theta):
        H,v=_forward(X,theta)
        deriv=(w*a)[:,None]*(1.-H*H)*v
        J=np.c_[((X[:,:,None]*deriv[:,None,:]).reshape(len(X),-1)),deriv,(w*a)[:,None]*H]
        return np.vstack([J,strength*np.eye(len(theta))])
    theta=least_squares(residual,initial,jac=jac,max_nfev=45,ftol=1e-9,xtol=1e-9).x
    A=[];b=[]
    for X,a,r,c,p in rows:
        q0=np.average(p,weights=c); scale=max(.00001,q0)
        H,_=_forward(X,theta)
        A.append(np.einsum("...h,...->h",H.reshape(-1,WIDTH),((a*c)/c.sum()).ravel(),optimize=True)/scale)
        b.append(np.average(r,weights=c)/scale)
    A=np.asarray(A);reg=np.trace(A.T@A)*.01+1e-15
    budget=np.linalg.solve(A.T@A+reg*np.eye(WIDTH),A.T@b)
    return dict(schema="angular-dose-mlp-1",weights=theta.tolist(),budget=budget.tolist(),
                snapshots=len(rows),seed=seed)


def readout(model,p,s,c,z,*,box):
    s,c=_fields(s,c,z,box)
    theta=np.asarray(model["weights"],dtype=float)
    budget=np.asarray(model["budget"],dtype=float)
    if (model.get("schema")!="angular-dose-mlp-1" or theta.shape!=(6*WIDTH,)
            or budget.shape!=(WIDTH,) or not np.isfinite(theta).all() or not np.isfinite(budget).all()):
        raise ValueError("Invalid trained weights for the dose network")
    u=local_bound(s,c,z,box)
    p=np.asarray(p,dtype=np.float64)
    if p.shape!=c.shape or np.min(p)<0. or np.max(p)>1. or not np.isfinite(p).all():
        raise ValueError("Invalid angular field")
    p=np.minimum(p,u);X,a=_descriptors(p,s,c,z,box)
    H,v=_forward(X,theta)
    raw=p+a*(H@v)
    atoms,photons,qmin,qmax=_inventory(c,s,u)
    q=np.sum(np.multiply(c,p+a*(H@budget),dtype=np.longdouble),dtype=np.longdouble)/atoms
    q=np.clip(q,qmin,qmax)
    reserve=0. if q==qmin and photons<=atoms else float(max(0.,photons-atoms*(1.-q)))
    return project(np.clip(raw,0.,u),c,float(q),u),reserve


def predict(model,source,capacity,z,*,box=256.,threads=1):
    raw,direct=encode(source,capacity,z,box=box,threads=threads)
    if direct:return raw,0.
    return readout(model,raw,source,capacity,z,box=box)
