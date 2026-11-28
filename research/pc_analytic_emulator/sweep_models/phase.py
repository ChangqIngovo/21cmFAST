"""Learn neutral-island membership and enforce it at fixed photon inventory.

Training uses continuous signed distances to xHI=0.5 and the corresponding
binary teacher classifications. Inference uses the native fields and v2 only.
"""
import numpy as np
from scipy.special import expit
from scipy.optimize import minimize

from research.pc_analytic_emulator.late_neutral import _bounded_mass, _weighted_mean
from . import operator_models as op


# One full spacing below 0.5 survives xHI -> 1-xHI -> 1-xHII in float64.
IONIZED_CEILING = .5 - np.spacing(.5)


def _samples(examples):
    selector=np.random.default_rng(34513)
    rows=[]
    for s,cap,es,base,teacher,z,box in examples:
        ids=np.flatnonzero(np.abs(base-.5)<.35)
        if len(ids)>6000:
            ids=selector.choice(ids,6000,replace=False)
        if not len(ids):
            continue
        x=op._matrix((s,cap,es,base,box),ids)
        rows.append((x,base.ravel()[ids],teacher.ravel()[ids]))
    return rows


def _design(x,model):
    center,scale,proj,bias=(np.asarray(model[k]) for k in ("center","scale","projection","hidden_bias"))
    std=np.clip((x-center)/scale,-4,4)
    return np.column_stack((np.ones(len(std)),std,np.tanh(std@proj+bias)))


def _fit_rows(rows):
    if not rows:
        return {"kind":"neutral_phase_v1","active":False}
    x,base,teacher=[np.concatenate(vals) for vals in zip(*rows)]
    # The high-confidence tails regularize the learned boundary. A small
    # displacement error at xHI=0.5 matters more than the same error far away.
    residual=teacher-base
    width=float(np.clip(np.quantile(abs(residual),.9),.006,.12))
    sample_w=np.exp(-.5*((base-.5)/max(.075,2*width))**2)
    center=np.average(x,axis=0,weights=sample_w)
    scale=np.sqrt(np.average((x-center)**2,axis=0,weights=sample_w))
    rng=np.random.default_rng(11123)
    model={"kind":"neutral_phase_v1","active":True,"center":center.tolist(),
           "scale":np.maximum(scale,.005).tolist(),
           "projection":rng.normal(0,1./np.sqrt(x.shape[1]),(x.shape[1],64)).tolist(),
           "hidden_bias":rng.uniform(-1,1,64).tolist(),"width":width}
    phi=_design(x,model)
    sw=sample_w/sample_w.sum()
    scaled=residual/width
    w=sw
    # Estimate teacher-v2 displacements from continuous labels before fitting
    # the sign of the margin. This uses information from near misses on either side.
    for _ in range(3):
        normal=phi.T@(w[:,None]*phi)
        normal.flat[::len(normal)+1]+=.001
        weights=np.linalg.solve(normal,phi.T@(w*scaled))
        w=sw/np.maximum(.5,abs(phi@weights-scaled))
    ref=weights
    x0=(base-.5)/width
    y=(teacher>=.5).astype(float)
    temp=max(.2,np.quantile(abs(phi@weights-scaled),.5))
    def objective(v):
        score=(x0+phi@v)/temp
        loss=np.dot(sw,np.logaddexp(0,score)-y*score)
        delta=v-ref
        # A quadratic prior ties the sparse binary interface to the continuous fit.
        return loss+.12*np.dot(delta,delta),phi.T@(sw*(expit(score)-y))/temp+.24*delta
    result=minimize(objective,weights,jac=True,method="L-BFGS-B",options={"maxiter":60,"ftol":1e-10})
    model["weights"]=result.x.tolist()
    return model


def fit(examples):
    """Fit the interface and select its amplitude across disjoint input realizations.

    Capacity correlations identify repeated snapshots of the same realization.
    A closely correlated pair is kept in the same fold even across redshifts.
    """
    data, groups, stages = [], [], []
    signatures=[]
    for example in examples:
        rows=_samples((example,))
        if not rows:
            continue
        _,cap,_,base,*_=example
        sig=np.asarray(cap).ravel()[np.linspace(0,cap.size-1,min(cap.size,256),dtype=int)]
        sig=sig-sig.mean()
        norm=np.linalg.norm(sig)
        sig=sig/norm if norm else np.zeros_like(sig)
        group=next((j for j,ref in enumerate(signatures) if ref.shape==sig.shape
                    and (ref@sig>.98 or np.array_equal(ref,sig))),len(signatures))
        if group==len(signatures):
            signatures.append(sig)
        data.append(rows[0]); groups.append(group)
        stages.append(_weighted_mean(base,cap))
    model=_fit_rows(data)
    if not model["active"]:
        return model
    gains=np.array([0.,.25,.5,.75,1.])
    scores=[]
    group=np.array(groups)
    if len(signatures)>=3:
        for g in np.unique(group):
            train=[row for row,gg in zip(data,groups) if gg!=g]
            sub=_fit_rows(train)
            if not sub["active"]:
                continue
            loss=[]
            for (x,base,teacher),gg,stage in zip(data,groups,stages):
                if gg!=g or stage>.2:
                    continue
                delta=_design(x,sub)@sub["weights"]*sub["width"]
                observed=teacher>=.5
                loss.append([np.mean((base+a*delta>=.5)!=observed) for a in gains])
            if loss:
                scores.append(np.mean(loss,axis=0))
    model["gain"]=float(gains[np.argmin(np.mean(scores,axis=0))]) if scores else .5
    return model


def mask(model,source,capacity,es,base,redshift,box_len):
    if model["kind"]!="neutral_phase_v1":
        raise ValueError("Unrecognized neutral phase model")
    result=np.asarray(base>=.5).copy()
    if not model["active"]:
        return result
    near=np.flatnonzero(abs(base-.5)<.35)
    if not len(near) or not model["gain"]:
        return result
    x=op._matrix((source,capacity,es,base,box_len),near)
    weight=np.asarray(model["weights"])
    for start in range(0,len(x),32768):
        sl=slice(start,start+32768)
        move=_design(x[sl],model)@weight*model["width"]*model["gain"]
        ids=near[sl]
        result.ravel()[ids]=base.ravel()[ids]+move>=.5
    return result


def _relax(bounds, alternate, scores, density, budget, *, remove):
    """Release the least-supported classifications until the target is feasible."""
    room=(bounds-alternate) if remove else (alternate-bounds)
    active=np.flatnonzero(room>0)
    order=active[np.argsort(scores.flat[active],kind="stable")]
    available=np.cumsum(density.flat[order]*room.flat[order],dtype=np.longdouble)
    if len(order):
        last=min(int(np.searchsorted(available,budget)),len(order)-1)
        # Release all equally ambiguous cells to preserve periodic equivariance.
        eligible=(room>0)&(scores<=scores.flat[order[last]])
        bounds[eligible]=alternate[eligible]


def project_mask(raw,predicted_mask,density,mobility,upper,target):
    """Bounded projection with a minimum set of confidence-ordered relaxations.

    Feasible neutral cells get xHI >= 0.5. Ionized cells use a strict upper
    bound that survives reconstruction from the ionized fraction. An
    incompatible requested phase assignment releases its least supported
    constraints while preserving the physical capacity and total neutral mass.
    """
    raw,density,mobility,upper=(np.asarray(x,dtype=np.float64) for x in (raw,density,mobility,upper))
    mask=np.asarray(predicted_mask)
    if (mask.dtype!=np.bool_ or raw.shape!=mask.shape or raw.shape!=density.shape
            or raw.shape!=mobility.shape or raw.shape!=upper.shape
            or not all(np.isfinite(a).all() for a in (raw,density,mobility,upper))
            or np.min(density)<=0 or np.min(mobility)<=0 or np.min(upper)<0 or np.max(upper)>1):
        raise ValueError("Expected aligned positive densities and a valid neutral-phase mask")
    feasible=_weighted_mean(upper,density)
    if not np.isfinite(target) or target<0 or target>feasible+3e-14:
        raise ValueError("Requested neutral mass violates physical bounds")
    target=min(target,feasible)
    neutral=mask & (upper>=.5)
    lo=np.where(neutral,.5,0.)
    hi=np.where(neutral,upper,np.minimum(upper,IONIZED_CEILING))
    den=density.sum(dtype=np.longdouble)
    mass=np.longdouble(target)*den
    # Confidence is measured by the continuous proposal's signed distance to
    # the interface. Demote low proposals first and promote high proposals first.
    lowmass=np.sum(lo*density,dtype=np.longdouble)
    highmass=np.sum(hi*density,dtype=np.longdouble)
    if mass<lowmass:
        _relax(lo,np.zeros_like(lo),raw-.5,density,lowmass-mass,remove=True)
    elif mass>highmass:
        _relax(hi,upper,.5-raw,density,mass-highmass,remove=False)
    floor=_weighted_mean(lo,density)
    width=hi-lo
    remainder=np.clip(target-floor,0.,_weighted_mean(width,density))
    projected=lo+_bounded_mass(raw-lo,mobility,density,width,remainder)
    if (np.any(projected<0) or np.any(projected>upper+8*np.finfo(float).eps)
            or abs(_weighted_mean(projected,density)-target)>5e-14):
        raise FloatingPointError("Failed conservative classified neutral-field projection")
    return np.minimum(projected,upper)
