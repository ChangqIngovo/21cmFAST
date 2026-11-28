"""Recover partially neutral cells from continuous, quantized and local exposure."""
import numpy as np
from scipy.optimize import least_squares
from research.pc_analytic_emulator import late_candidate as ref
from research.pc_analytic_emulator.sweep_models import inference, transport_models


def region(inputs, baseline):
    s, a = inputs['source'], inputs['capacity']
    total = np.sum(a, dtype=np.float64)
    return float(np.sum(s)/total), float(np.sum(a*baseline['xHI'])/total)


def features(inputs, baseline):
    source, atoms, es = (inputs[k] for k in ('source','capacity','native_es_xHI'))
    norm = np.mean(atoms)
    local = source/atoms
    layers = list(transport_models._timing(source, atoms))
    near, far, onset, delta, rise_n, fall_n, rise_f, fall_f, margin = layers
    b = baseline['xHI']
    d = atoms/norm
    possible = (margin>-.65) | (b>0)
    cols = [margin, np.ones_like(b), b, np.maximum(margin,0), near, far,
            rise_n/32, fall_n/32, rise_f/32, fall_f/32,
            local, (d-1)/(d+1), 1-onset, delta, es]
    ids=np.flatnonzero(possible)
    return ids, np.column_stack([a.ravel()[ids] for a in cols]), np.maximum(1-local.ravel()[ids],0.)


def solve(rows, kind):
    # Zero labels constrain the positive part, leaving signed latent margins unobserved.
    x = np.vstack([r[0] for r in rows])
    upper = np.concatenate([r[1] for r in rows])
    y = np.concatenate([r[2] for r in rows])
    if kind=='direct':
        ix=[0,1,2,3,4,5]
    elif kind=='quantized':
        ix=[0,1,2,3,4,5,6,7,8,9,10]
    elif kind=='environment':
        ix=list(range(x.shape[1]))
    else:
        raise ValueError('Unknown terminal-field basis')
    x=x[:,ix]
    prior = np.zeros(len(ix)); prior[0]=1.
    # A per-class balance retains the sparsely surviving cells at late times.
    w=np.where(y>0.,1., np.sqrt(max(1,np.count_nonzero(y))/max(1,np.count_nonzero(y==0))))
    scale=np.sqrt(max(1,np.count_nonzero(y))*.00005)
    def residual(c):
        return np.r_[w*(np.clip(x@c,0.,upper)-y),scale*(c-prior)]
    def jac(c):
        v=x@c
        valid=(v>0)&(v<upper)
        return np.vstack((x*(w*valid)[:,None],scale*np.eye(len(ix))))
    fitted=least_squares(residual,prior,jac=jac,max_nfev=100,ftol=1e-10).x
    return dict(kind=kind,indices=ix,coefficients=fitted.tolist())


def fit_maximum(parameters, examples):
    from scipy.optimize import isotonic_regression
    pairs=[]
    for x, upper, actual in examples:
        latent=x[:,parameters['indices']]@parameters['coefficients']
        peak=np.minimum(latent,upper).max(initial=-.65)
        pairs.append((peak,actual))
    ordered=np.array(sorted(pairs))
    unique,index,count=np.unique(ordered[:,0],return_index=True,return_counts=True)
    average=np.add.reduceat(ordered[:,1],index)/count
    y=isotonic_regression(average,weights=count.astype(float)).x
    return dict(margins=unique.tolist(),peaks=y.tolist())


def raw(parameters, descriptors, shape, gain=1., maximum=None):
    ids,x,upper=descriptors
    field=np.zeros(shape,dtype=np.float64)
    if not len(ids):
        return field
    latent=x[:,parameters['indices']]@parameters['coefficients']
    if maximum:
        peak=np.minimum(upper,latent).max()
        target=np.interp(peak,maximum['margins'],maximum['peaks'])
        latent=latent+(target-peak)
    field.ravel()[ids]=np.clip(gain*latent,0.,upper)
    return field


def terminal_result(inputs, original, neutral):
    a,s=inputs['capacity'],inputs['source']
    atoms=np.sum(a,dtype=np.longdouble)
    emitted=np.sum(s,dtype=np.longdouble)
    head_mass=np.sum(a.astype(np.longdouble)*neutral,dtype=np.longdouble)
    absorbed=np.clip(atoms-head_mass,0,min(atoms,emitted))
    reserve=emitted-absorbed
    count=float(absorbed)
    if np.longdouble(count)>min(atoms,emitted):
        count=float(np.nextafter(count,0.))
    ion=1-neutral
    return dict(original,xHI=1-ion,xHII=ion,predicted_absorbed_photons=count,
                predicted_unabsorbed_photons=float(reserve),
                absorption_efficiency=count/float(min(atoms,emitted)) if emitted else 1.)


def predict(model, inputs, baseline, z, box, *, descriptors=None, original=None):
    load, q = region(inputs,baseline)
    if q>model['qmax'] or load>=model['load_max'] or load<1.:
        if original is not None:
            return original
        return inference.predict(model['spatial'],inputs,baseline,redshift=z,box_len=box)
    if descriptors is None:
        descriptors=features(inputs,baseline)
    neutral=raw(model['fit'],descriptors,baseline['xHI'].shape,model['gain'],model.get('maximum'))
    return terminal_result(inputs,baseline,neutral)
