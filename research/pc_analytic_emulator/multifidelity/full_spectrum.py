"""Fit and verify a bounded all-shell response using native, independently predicted v2 power."""
from __future__ import annotations
from functools import lru_cache
import numpy as np
from scipy import fft
from scipy.sparse.linalg import LinearOperator,cg
from research.pc_analytic_emulator.late_neutral import _weighted_mean,_bounded_mass

@lru_cache(2)
def grid(n,box):
    axis=(fft.fftfreq(n)*n).astype(np.float32);last=np.arange(n//2+1)
    r=np.sqrt(axis[:,None,None]**2+axis[None,:,None]**2+last[None,None,:]**2)
    shell=np.full(r.shape,-1,'i2');names=[]
    weights=np.broadcast_to(np.where((last==0)|(last==n//2),1.,2.),r.shape)
    bounds=(0.,min(box/32.,n/4),n/4,n/2)
    for b,(lo,hi) in enumerate(zip(bounds[:-1],bounds[1:])):
        region=(r>0)&(r>=lo)&(r<hi)
        bins=np.floor(np.where(region,r,0.)+.5).astype('i2')
        for k in np.unique(bins[region]):
            shell[region&(bins==k)]=len(names);names.append((b,int(k)))
    keep=np.flatnonzero(shell.ravel()>=0)
    return keep,shell.ravel()[keep].astype('i4'),weights.ravel()[keep],names


def amplitudes(field,box):
    n=len(field);idx,ids,weights,names=grid(n,box)
    f=fft.rfftn(field,norm='ortho')
    vals=f.ravel()[idx]
    return np.sqrt(np.bincount(ids,weights=weights*abs(vals)**2)/field.size)


def apply(model,shape,base,capacity,upper,box=256.,weight=1.):
    n=len(shape);idx,ids,w,names=grid(n,box)
    if model['n']!=n or model['box']!=box or list(map(list,names))!=list(map(list,model['bins'])):
        raise ValueError('Spectrum geometry changed')
    p=np.asarray(shape,dtype=float);rho=capacity/capacity.mean()
    q=_weighted_mean(p,rho)
    if q<=0 or q>=.2:return p.copy()
    if 'rows' in model and all('baseline_mass' in r for r in model['rows']):
        reference=_weighted_mean(base,rho)
        if reference<=0:return p.copy()
        separation=min(abs(np.log(reference/row['baseline_mass'])) for row in model['rows'])
        weight*=float(np.clip((.50-separation)/.28,0.,1.))
        if not weight:return p.copy()
    old=shape*rho
    levels=tuple(model.get('phase_levels',(.5,)))
    lo=np.zeros_like(p);hi=upper.copy()
    for lev in levels:
        # Account for the last complement round trip in double precision.
        # Retain existing cells exactly on a classification boundary.
        lo=np.where(p>=lev,np.maximum(lo,np.minimum(p,lev+6.e-16)),lo)
        hi=np.where(p<lev,np.minimum(hi,np.maximum(p,lev-6.e-16)),hi)
    low=rho*lo;height=rho*hi-low
    if np.min(height)<-1.e-13:raise ValueError('Inconsistent threshold bounds')
    m=rho*(.02+np.sqrt(np.maximum(0.,p*(upper-p))))
    orig=np.mean(old-low)
    def proj(raw):return low+_bounded_mass(raw-low,m,np.ones_like(rho),height,orig)
    N=p.size;K=len(names);gain=np.asarray(model['log_gain'])
    first=amplitudes(old,box);ref=amplitudes(base*rho,box)*np.exp(gain)
    high=np.array([b>0 for b,k in names])
    target=first.copy();target[high]=first[high]*(ref[high]/first[high])**weight
    def observe(y):
        f=fft.rfftn(y,norm='ortho').ravel()[idx]
        return f,np.sqrt(np.bincount(ids,weights=w*abs(f)**2)/N)
    field=old.copy();mf,amp=observe(field)
    shape_f=(n,n,n//2+1)
    for _ in range(6):
        delta=target-amp
        if max(abs(delta/target))<1.e-5:break
        interior=(field>low+1.e-12)&(field<low+height-1.e-12)
        motion=m*(interior+.24*((~interior)&(height>1.e-12)))
        mean=motion.mean();mfj=mf/amp[ids]
        def domain(par):
            sparse=np.zeros(shape_f,complex)
            sparse.ravel()[idx]=mfj*par[ids]
            return fft.irfftn(sparse,s=p.shape,norm='ortho')
        def step(par):
            d=domain(par)
            return motion*(d-np.mean(motion*d)/mean)
        def gram(par):
            fd=fft.rfftn(step(par),norm='ortho').ravel()[idx]
            return np.bincount(ids,weights=w*(mfj.conj()*fd).real,minlength=K)/N+1.e-5*par
        a=LinearOperator((K,K),matvec=gram,dtype=float)
        pars,_=cg(a,delta,rtol=.015,maxiter=22)
        direction=domain(pars);direction=m*(direction-np.mean(motion*direction)/mean)
        before=np.linalg.norm(delta/target)
        for rate in (1.,.5,.25,.125):
            candidate=proj(field+rate*direction);trial,now=observe(candidate)
            if np.linalg.norm((target-now)/target)<before:
                field,mf,amp=candidate,trial,now
                break
        else:break
    p=lo+_bounded_mass(np.clip(field/rho,lo,hi)-lo,m,rho,hi-lo,max(0.,q-_weighted_mean(lo,rho)))
    p=1.-(1.-p)
    if (abs(_weighted_mean(p,rho)-q)>1.e-12 or any(not np.array_equal(p>=t,shape>=t) for t in levels)
            or np.max(p-upper)>1.e-12 or np.min(p)<0):raise ArithmeticError('Field constraints violated')
    return p
