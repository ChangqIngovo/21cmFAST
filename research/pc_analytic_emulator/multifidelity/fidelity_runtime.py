"""Conservative extrapolation of a pair of reduced-dose radiation fields."""
import numpy as np
from scipy.ndimage import uniform_filter,maximum_filter
from research.pc_analytic_emulator import late_candidate as C
from research.pc_analytic_emulator.late_neutral import _bounded_mass,_weighted_mean

def derivative_fields(low,high,es,source,capacity):
    # The coarse-fidelity difference is the discretization error indicator.
    d=high-low
    for x in (d,d*high,d*high**2,d*high**3,d*(high>.5),d*np.tanh(6*d),
              d*(es-high),d*np.tanh(source/capacity),d*np.tanh(capacity/capacity.mean()-1)):
        yield x
    for size in (3,7,15):
        broad=uniform_filter(d,size,mode='wrap')
        smooth=uniform_filter(high,size,mode='wrap')
        yield broad
        yield broad*high
        yield d*(high-smooth)

def neural_input(source,capacity,es,low,high,index):
    d=high-low
    L=[]
    def take(field):L.append(np.asarray(field).ravel()[index].astype('f4'))
    for x in derivative_fields(low,high,es,source,capacity):take(x)
    for x in (low,high,es,(high-low)**2,source/capacity,capacity/capacity.mean(),
              np.sqrt(high*(1.-high))):take(x)
    for size in (3,7):
        for x in (low,high,d,es):
            avg=uniform_filter(x,size,mode='wrap');take(avg)
            take(np.maximum(0.,uniform_filter(x*x,size,mode='wrap')-avg*avg))
    return np.column_stack(L)

def learned_shape(model,source,capacity,es,low,high):
    live=maximum_filter((low>0)|(high>0),3,mode='wrap')
    idx=np.flatnonzero(live)
    x=neural_input(source,capacity,es,low,high,idx)
    a=np.clip((x-np.asarray(model['center'],'f4'))/np.asarray(model['scale'],'f4'),-5,5)
    for i,(w,b) in enumerate(model['layers']):
        a=a@np.asarray(w,'f4')+np.asarray(b,'f4')
        if i+1<len(model['layers']):a=np.tanh(a)
    mobility=.0003+.24*np.sqrt(high*(1.-high))+.2*np.abs(high-low)
    raw=high.copy();raw.ravel()[idx]+=model['unit']*mobility.ravel()[idx]*a.ravel()
    return raw

def predict(model,source,capacity,es,low,high,redshift,box_len):
    lo,hi=np.asarray(low['xHI']),np.asarray(high['xHI'])
    if not (lo.shape==hi.shape==capacity.shape==es.shape==source.shape):
        raise ValueError('The coarse-dose fields and native grids must coincide')
    if (not np.isfinite(lo).all() or not np.isfinite(hi).all()
          or min(lo.min(),hi.min())<0 or max(lo.max(),hi.max())>1):
        raise ValueError('Invalid reduced-dose neutral fraction')
    true_scale=model['field_drift']
    if isinstance(true_scale,dict):
        raw=learned_shape(true_scale,source,capacity,es,lo,hi)
    elif isinstance(true_scale,list):
        raw=hi.copy()
        for coef,f in zip(true_scale,derivative_fields(lo,hi,es,source,capacity),strict=True):
            raw+=coef*f
    else:raw=hi+true_scale*(hi-lo)
    photons=source.sum(dtype=np.longdouble)
    atoms=capacity.sum(dtype=np.longdouble)
    sm,lg=(np.longdouble(v['unabsorbed']) for v in (low,high))
    reserve=lg+model['reserve_drift']*(lg-sm)
    upper=C.local_bound(source,capacity,redshift,box_len)
    minreserve=max(0.,photons-atoms)
    maxreserve=photons-atoms*(1.-np.longdouble(_weighted_mean(upper,capacity)))
    reserve=np.clip(reserve,minreserve,max(minreserve,maxreserve))
    uses=photons-reserve
    target=float(np.clip(1.-uses/atoms,0.,_weighted_mean(upper,capacity)))
    # Corrections to truly absent islands should stay absent. Feasible inventory
    # is projected on the mature partially neutral boundaries first.
    mobility=1.e-6+np.sqrt(np.maximum(0.,hi*(upper-hi)))+.1*np.abs(hi-lo)
    shape=_bounded_mass(raw,mobility,capacity/capacity.mean(),upper,target)
    ion=1.-shape
    stored=float(uses)
    if np.longdouble(stored)>min(photons,atoms):stored=float(np.nextafter(stored,0.))
    return dict(xHI=1.-ion,xHII=ion,raw_xHI=raw.clip(0.,1.),raw_xHII=1.-raw.clip(0.,1.),
                latent_xHII=1.-hi,predicted_unabsorbed_photons=float(reserve),
                predicted_absorbed_photons=stored,absorption_efficiency=float(stored/min(atoms,photons)) if photons>0 else 1.)
