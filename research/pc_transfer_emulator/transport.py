"""Native fractional exposure features and a calibrated continuous-field readout."""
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
    with tempfile.TemporaryDirectory(prefix="pc_ordered_features_") as tmp:
        binary = Path(tmp) / "ordered.so"
        subprocess.run([os.environ.get("CXX", "g++"), "-O3", "-std=c++17", "-fopenmp", "-shared",
                        "-fPIC", str(Path(__file__).with_name("ordered_features.cpp")), "-o", str(binary)],
                       check=True, timeout=120)
        kernel = ctypes.CDLL(str(binary)).ordered_features
    kernel.argtypes = [ctypes.c_int]*4 + [ctypes.c_void_p]*9
    kernel.restype = ctypes.c_int
    return kernel


@lru_cache(maxsize=4)
def _geometry(n):
    starts, offsets, weights = _offsets(n, 96)
    vectors, _ = directions(96)
    blocks, distances = [], []
    for i,v in enumerate(vectors):
        crossing = np.divide(.5, np.abs(v), out=np.full(3, np.inf), where=v!=0)
        spacing = crossing*2
        points = offsets[starts[i]:starts[i+1]]
        blocks.extend([(0, 0, 0), *points])
        for j in range(len(points)+1):
            nearest = crossing.min()
            distances.append(nearest)
            same = crossing<=nearest+1.e-10
            crossing[same] += spacing[same]
    _, ranks = np.unique(np.round(distances, 8), return_inverse=True)
    return (np.ascontiguousarray(starts+np.arange(97,dtype=np.int32)), np.asarray(blocks,dtype=np.int32),
            np.ascontiguousarray(ranks,dtype=np.int32), np.ascontiguousarray(weights,dtype=np.float64))


def features(source, capacity, *, layers=4, context=None, threads=None):
    """Return the predicted neutral fraction and independent escaping source counts.

    Pools fixed native source prefixes with a hidden exhaustion batch, crossing rank
    and fractional transmission per site. The number of layers is fixed at inference.
    """
    s,c=(np.asarray(a,dtype=np.float64) for a in (source,capacity))
    if (s.ndim!=3 or len(set(s.shape))!=1 or s.shape!=c.shape or not 8<=len(c)<=128
            or not np.isfinite(s).all() or not np.isfinite(c).all() or s.min()<0 or c.min()<=0
            or type(layers) is not int or not 1<=layers<=64):
        raise ValueError("Expected aligned positive capacities and nonnegative sources on a cubic grid")
    if threads is None:
        threads=int(os.environ.get("OMP_NUM_THREADS","1").split(",")[0])
    if type(threads) is not int or threads<1:
        raise ValueError("Invalid OpenMP thread count")
    if np.all(s<=c):
        # An optically thick source-free neighbourhood has no outbound dose.
        return 1.-s/c, 0.
    if np.all(s>=c):
        return np.zeros_like(c), float(np.sum(s-c,dtype=np.longdouble))
    if context is None:
        from research.pc_analytic_emulator.late_campaign.neural_runtime import encoder
        context=encoder.exposure(s,c,depth=16,threads=threads)
    onset=np.ascontiguousarray(context[3],dtype=np.float64)
    if onset.shape!=c.shape or not np.isfinite(onset).all() or onset.min()<0 or onset.max()>1:
        raise ValueError("Invalid native onset")
    norm=float(c.max())
    s=np.ascontiguousarray(s/norm); c=np.ascontiguousarray(c/norm)
    starts,offsets,rank,weights=_geometry(len(c))
    result=np.empty_like(c); escape=np.zeros(1)
    args=(starts,offsets,rank,weights,s,c,onset,result,escape)
    rc=_kernel()(len(c),int(rank.max())+1,min(32,threads),layers,*[a.ctypes.data for a in args])
    if rc:
        raise RuntimeError(f"Ordered angular feature extraction failed with status {rc}")
    return result,float(escape[0]*norm)


def _basis(front, capacity, z, box_len, grid_dimension):
    """Three smooth residuals vanish at the two ionization endpoints."""
    from scipy.ndimage import gaussian_filter
    c = np.asarray(capacity, dtype=np.float64)
    depth = (1.7309929927226386 * (1.+z)**2 * box_len/grid_dimension) * c/c.mean()
    # Optical softening is largest in cells with few atoms per unit area.
    scale = front*(1.-front)/np.sqrt(np.maximum(depth, 1.))
    local = gaussian_filter(front, .8, mode="wrap") - front
    return (scale, scale*(2.*front-1.), scale*local)


def _inventory(c, s, u):
    atoms = np.sum(c, dtype=np.longdouble)
    photons = np.sum(s, dtype=np.longdouble)
    floor = max(np.longdouble(0.), 1.-photons/atoms)
    ceil = np.sum(np.multiply(c,u,dtype=np.longdouble),dtype=np.longdouble)/atoms
    if floor > ceil + 128*np.finfo(float).eps:
        raise ValueError("Input bounds cannot absorb the emitted photon inventory")
    return atoms, photons, floor, max(floor,ceil)


def _fit_normal_equations(matrix, rhs):
    return np.linalg.solve(matrix + np.eye(3)*(np.trace(matrix)*.01+1e-15),rhs).tolist()


def fit_precomputed(samples, *, box_len=256., grid_dimension=None, layers=16):
    """Fit two readouts from training (angular neutral feature, atoms, z, upper, teacher) pairs."""
    spatial, budget = np.zeros((3,3)), np.zeros((3,3))
    rhs, budget_rhs = np.zeros(3), np.zeros(3)
    count = 0
    for p,c,z,u,t in samples:
        p,c,u,t=(np.asarray(v,dtype=np.float64) for v in (p,c,u,t))
        if (p.shape!=c.shape or p.shape!=u.shape or p.shape!=t.shape or p.ndim!=3
                or not all(np.isfinite(a).all() for a in (p,c,u,t))
                or p.min()<0. or p.max()>1. or t.min()<0. or t.max()>1. or c.min()<=0.
                or not np.isfinite(z) or z<0. or not np.isfinite(box_len) or box_len<=0.):
            raise ValueError("Invalid training grids or geometry")
        p=np.minimum(p,u)
        basis=_basis(p,c,z,box_len,grid_dimension or len(c))
        delta=t-p
        # Equal snapshot weight and continuous emphasis on the sparse high-neutral tail.
        w=1.+2.*p**8/max(.0001,np.mean(p**8))
        w/=w.sum()
        for i,a in enumerate(basis):
            rhs[i]+=np.sum(w*a*delta)
            for j,b in enumerate(basis):
                spatial[i,j]+=np.sum(w*a*b)
        pooled=np.array([np.average(a,weights=c) for a in basis])
        scale=max(0.00001,float(np.average(p,weights=c)))
        budget+=np.outer(pooled,pooled)/(scale*scale)
        budget_rhs+=pooled*(np.average(delta,weights=c)/(scale*scale))
        count+=1
    if not count:
        raise ValueError("No training snapshots")
    return dict(schema="ordered-exposure-1",layers=int(layers), training_snapshots=count,
                field_weights=_fit_normal_equations(spatial,rhs),
                mass_weights=_fit_normal_equations(budget,budget_rhs))


def fit(samples, *, box_len=256., layers=16):
    """Fit from a reusable sequence of (native ES, source, capacity, z, upper, teacher)."""
    rows=samples() if callable(samples) else samples
    def generate():
        for x,s,c,z,u,t in rows:
            p,_=features(s,c,layers=layers)
            yield p,c,z,u,t
    return fit_precomputed(generate(),box_len=box_len,layers=layers)


def readout(model, front, source, capacity, z, upper, *, box_len=256., grid_dimension=None):
    """Produce a bounded field and distinct learned atom-weighted mass inventory."""
    from research.pc_analytic_emulator.late_campaign.neural_runtime.projection import project
    if model.get("schema")!="ordered-exposure-1":
        raise ValueError("Unknown ordered-exposure model")
    c,s,u,p=(np.asarray(a,dtype=np.float64) for a in (capacity,source,upper,front))
    if (c.shape!=s.shape or c.shape!=u.shape or c.shape!=p.shape or c.ndim!=3 or not c.size
            or not all(np.isfinite(a).all() for a in (c,s,u,p)) or c.min()<=0. or s.min()<0.
            or u.min()<0. or u.max()>1. or p.min()<0. or p.max()>1.
            or not np.isfinite(z) or z<0. or not np.isfinite(box_len) or box_len<=0.):
        raise ValueError("Invalid source, capacity, features, or bounds")
    coefs, budget=(np.asarray(model[k],dtype=np.float64) for k in ("field_weights","mass_weights"))
    if any(a.shape!=(3,) or not np.isfinite(a).all() for a in (coefs,budget)):
        raise ValueError("Invalid readout weights")
    p=np.minimum(p,u)
    basis=_basis(p,c,z,box_len,grid_dimension or len(c))
    a,photons,floor,ceiling=_inventory(c,s,u)
    q=np.sum(np.multiply(p,c,dtype=np.longdouble),dtype=np.longdouble)/a
    y=p.copy()
    for b,w,wq in zip(basis,coefs,budget):
        y+=w*b
        q+=wq*np.sum(np.multiply(b,c,dtype=np.longdouble),dtype=np.longdouble)/a
    q=np.clip(q,floor,ceiling)
    reserve=max(np.longdouble(0.),photons-a*(1.-q))
    # At a source-limited snapshot with an exactly closed domain, account for
    # roundoff in the scalar q using the independent photon total directly.
    if q==floor and photons<=a:
        reserve=np.longdouble(0.)
    y=project(np.clip(y,0.,u),c,float(np.clip(q,0.,1.)),u)
    return y,float(reserve)


def predict(model, native, source, capacity, z, upper, *, box_len=256.):
    """Native-only inference, with the angular closure calibrated on separate paired snapshots."""
    if np.shape(native)!=np.shape(capacity):
        raise ValueError("Native snapshot and capacity shape differ")
    p,_=features(source,capacity,layers=model["layers"])
    return readout(model,p,source,capacity,z,upper,box_len=box_len)


@lru_cache(maxsize=1)
def _fast_kernel():
    with tempfile.TemporaryDirectory(prefix="pc_ordered_pool_") as tmp:
        binary=Path(tmp)/"pool.so"
        subprocess.run([os.environ.get("CXX","g++"),"-O3","-std=c++17","-fopenmp","-shared",
                        "-fPIC",str(Path(__file__).with_name("fast_ordered.cpp")),"-o",str(binary)],
                       check=True, timeout=120)
        k=ctypes.CDLL(str(binary)).fast_ordered
    k.argtypes=[ctypes.c_int]*3+[ctypes.c_void_p]*9
    k.restype=ctypes.c_int
    return k


def compact(source,capacity,onset,*,layers=4,threads=1):
    """Evaluate a single-pass 32-rank approximation per layer from a native opening-time field."""
    s,c,t=(np.asarray(a,dtype=float) for a in (source,capacity,onset))
    if (s.ndim!=3 or s.shape!=c.shape or s.shape!=t.shape or len(set(s.shape))!=1
            or not 8<=len(s)<=128 or not all(np.isfinite(v).all() for v in (s,c,t))
            or s.min()<0. or c.min()<=0. or t.min()<0. or t.max()>1.
            or type(threads) is not int or not 1<=threads<=32
            or type(layers) is not int or not 1<=layers<=64):
        raise ValueError("Invalid fields, depth, or worker count")
    norm=c.max()
    s=np.ascontiguousarray(s/norm);c=np.ascontiguousarray(c/norm);t=np.ascontiguousarray(t)
    starts,offsets,rank,weights=_geometry(len(c))
    # Resolve the first 16 events separately, then compress the long-distance tail.
    tail=int(rank.max())-15
    if tail>16:
        rank=np.where(rank<16,rank,16+16*(rank-16)//tail).astype(np.int32)
    p=np.empty_like(c);e=np.zeros(1)
    args=(starts,offsets,rank,weights,s,c,t,p,e)
    status=_fast_kernel()(len(c),threads,layers,*[a.ctypes.data for a in args])
    if status:
        raise RuntimeError(f"Compact ordered angular pooling failed with status {status}")
    return p,float(e[0]*norm)
