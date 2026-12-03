"""Neutral-inventory corrections from the angular distribution of incident sources.

The receptive field comprises 26 oriented columns on a periodic grid.
For each column we measure nearby photon surplus, intervening neutral gas,
and the incoming source intensity attenuated by that neutral column. Learned
coefficients correct the frozen local neutral estimate at common global mass.
"""
from itertools import product
from . import local_models, operator_models
import numpy as np
from research.pc_analytic_emulator import exposure_features as exposure
from scipy.ndimage import gaussian_filter


def variants():
    return ("column_ridge", "column_rff", "column_relu", "exposure_ridge", "exposure_rff", "exposure_mlp", "exposure_wavelet_mlp")


def _timing(source, capacity):
    """Continuous-dose and quantized-opacity responses of the donor stencil.

    Starting from a source-only saturation time, a fixed number of exposure
    layers estimate when each cell opens to irradiation from behind. Three
    readouts pool incident emission with the current opacity schedule and
    with adjacent exposure-bin endpoints. No stored teacher state is used.
    """
    norm = np.mean(capacity)
    photons = np.ascontiguousarray(source/norm, dtype=float)
    atoms = np.ascontiguousarray(capacity/norm, dtype=float)
    start, offsets, angles = exposure._offsets(len(atoms),96)
    kernel = exposure._kernel().time_features
    current = np.divide(atoms,photons,out=np.ones_like(atoms),where=photons>atoms)
    near,far,out = [np.empty_like(atoms) for _ in range(3)]
    escaped = np.empty(1)
    def layer(schedule):
        kernel(len(atoms),len(angles),*[a.ctypes.data for a in 
               (start,offsets,angles,photons,atoms,schedule)],1.,1.,0.,
               *[a.ctypes.data for a in (out,near,far,escaped)])
    for _ in range(12):
        layer(current)
        current,out = out,current
    layer(current)
    nc,fc = near/atoms,far/atoms
    yield np.clip(nc,0,4)
    yield np.clip(fc,0,4)
    yield current
    yield (out-current)
    low=np.floor(current*32)/32
    high=np.ceil(current*32)/32
    layer(low)
    near_low,far_low = near/atoms,far/atoms
    layer(high)
    near_high,far_high = near/atoms,far/atoms
    for minus,at,plus in ((near_low,nc,near_high),(far_low,fc,far_high)):
        yield np.clip(32*(minus-at),0,8)
        yield np.clip(32*(at-plus),0,8)
    yield np.clip(1-photons/atoms-nc-fc,-1.,1.)


def _descriptors(source, capacity, es, base, redshift, length, timing=False, wavelets=False):
    d = capacity / np.mean(capacity)
    s = source / np.mean(capacity)
    b = np.asarray(base)
    dx = length / len(d)
    q = float(np.mean(d*b))
    upper = np.maximum(1-s/d, 0.)
    gap = np.maximum(upper - b, 0.)
    # The affine response vanishes in distant ionized cells and changes most
    # strongly on partially neutral fronts with appreciable external flux.
    support = gaussian_filter(b, max(.7, 4./dx), mode="wrap")
    mobility = np.minimum(1., 10*b+.24*support) * np.minimum(1., 12*gap+.1)
    margin = np.minimum(b, gap)
    yield mobility
    yield b
    yield upper
    yield es
    yield np.log(d)
    yield es-b
    yield gap
    yield np.sqrt(np.maximum(margin, 0.))
    yield support
    yield np.full_like(b,q)
    yield np.full_like(b,s.mean())
    yield np.full_like(b,1/(1+redshift))
    # The projected excess is a lower-cost proxy for outward photons.
    surplus = np.maximum(s-d, 0.)
    transmitted = np.maximum(s-(1-b)*d, 0.)
    source_minus_ionized = s - (1-b)*d
    for radius in (4.,12.,28.):
        sigma=radius/dx
        mass=gaussian_filter(d,sigma,mode="wrap")
        yield gaussian_filter(d*b,sigma,mode="wrap")/mass
        yield gaussian_filter(surplus,sigma,mode="wrap")/mass
    axes=(0,1,2)
    dirs=[v for v in product((-1,0,1),repeat=3) if any(v)]
    photon_mean=np.zeros_like(d)
    photon_second=np.zeros_like(d)
    photon_max=np.zeros_like(d)
    transparent=np.zeros_like(d)
    attenuated=np.zeros_like(d)
    dose_inter=np.zeros_like(d)
    dose_outer=np.zeros_like(d)
    deficit_mean=np.zeros_like(d)
    norm=0.
    for v in dirs:
        # Weight each shell step by area and use physical distance along axes
        # and face/body diagonals. Both senses of every ray are sampled.
        dr=np.linalg.norm(v)
        weight=1./dr**2
        norm+=weight
        column=np.zeros_like(d)
        flux=np.zeros_like(d)
        signed=np.zeros_like(d)
        previous=0
        for j in (1,2,4,8):
            shift=tuple(j*k for k in v)
            beam=np.exp(-2.5*np.minimum(column,20.))
            distance=j*dr*dx
            thickness=(j-previous)*dr*dx
            # Integrate incident fluence with a smooth finite travel scale.
            kernel=np.exp(-distance/32.)*thickness/8.
            excess=np.roll(surplus,shift,axes)
            sray=np.roll(transmitted,shift,axes)
            d0=np.roll(d*b,shift,axes)
            signed+=kernel*np.roll(source_minus_ionized,shift,axes)
            dose=kernel*(.75*excess+.25*sray)*beam
            flux+=dose
            if j<=2:
                dose_inter+=weight*dose
            else:
                dose_outer+=weight*dose
            column += d0*thickness/8.
            previous=j
        photon_mean+=weight*flux
        photon_second+=weight*flux**2
        photon_max=np.maximum(photon_max,flux)
        transparent+=weight*np.exp(-2.5*np.minimum(column,20.))
        attenuated+=weight*column/(1.+column)
        deficit_mean+=weight*np.minimum(signed,0.)
    f=photon_mean/norm
    yield np.log1p(f)
    yield np.log1p(np.sqrt(np.maximum(0.,photon_second/norm-f*f)))
    yield np.log1p(photon_max)
    yield transparent/norm
    yield attenuated/norm
    yield np.log1p(dose_inter/norm)
    yield np.log1p(dose_outer/norm)
    yield deficit_mean/norm
    if timing:
        yield from _timing(source,capacity)
    if wavelets:
        yield from operator_models._channels(source,capacity,es,base,length)


def _sample(source,capacity,es,b,y,z,box,rng,max_size,timing,wavelets):
    features=iter(_descriptors(source,capacity,es,b,z,box,timing,wavelets))
    m=next(features)
    available=(m>1.e-7)&(capacity>source)
    # Concentrate the sample near candidate islands while retaining dark
    # cells adjacent to them to learn mistakes in neutral phase presence.
    positive=np.flatnonzero(available & (b>.001))
    edge=np.flatnonzero(available & (b<=.001))
    chunks=[]
    for subset, limit in ((positive,max_size),(edge,max_size//6)):
        if subset.size:
            chunks.append(rng.choice(subset,min(limit,subset.size),replace=False))
    if not chunks:
        return None
    idx=np.concatenate(chunks)
    x=np.column_stack([f.ravel()[idx] for f in features])
    return x,m.ravel()[idx],(y-b).ravel()[idx]


def _basis(x,model):
    if model["variant"].endswith("ridge"):
        return np.column_stack((np.ones(len(x)),x,x**2,x[:,:1]*x,x[:,5:6]*x))
    w=np.asarray(model["projection"])
    a=x@w+np.asarray(model["bias"])
    if model["variant"].endswith("rff"):
        a=np.cos(a)
    else:
        a=np.maximum(a,0.)
    return np.column_stack((np.ones(len(x)),x,a))


def fit(examples,variant):
    return fit_many(examples,(variant,))[variant]


def fit_many(examples,names=None):
    """Fit multiple heads on the same sampled rows and column calculations."""
    if names is None:
        names=variants()
    if not names or not set(names).issubset(variants()):
        raise ValueError("Unknown angular-column model")
    rng=np.random.default_rng(51934)
    pieces=[]
    timing=any(name.startswith("exposure") for name in names)
    wavelets="exposure_wavelet_mlp" in names
    for s,d,es,b,y,z,L in examples:
        part=_sample(s,d,es,b,y,z,L,rng,20000,timing,wavelets)
        if part is not None:
            pieces.append(part)
    if not pieces:
        raise ValueError("No neutral training interfaces")
    x,m,y=map(np.concatenate,zip(*pieces))
    # The same row subset is exposed to each feature family.
    counts={"angular":25,"timing":34}
    models={}
    for name in names:
        nfeat=(x.shape[1] if name=="exposure_wavelet_mlp"
               else counts["timing"] if name.startswith("exposure") else counts["angular"])
        models[name]=_fit_arrays(x[:,:nfeat],m,y,name)
    return models


def _fit_arrays(x,m,y,variant):
    rng=np.random.default_rng(51934)
    center=np.mean(x,axis=0)
    scale=np.maximum(np.std(x,axis=0),.025)
    model=dict(variant=variant,center=center.tolist(),scale=scale.tolist())
    interface=np.abs(x[:,0]-.5)<.08
    if variant.endswith("_mlp"):
        # The nonlinear readout is shared with the native-field MLP. Include
        # unmodified xHI as its first column for the supervision on the front.
        model['network']=local_models._mlp(x,y)
        if interface.sum()>=32:
            residual=y[interface]-np.minimum(1.,5*m[interface])*local_models._infer(x[interface],model['network'])
            model['interface_width']=float(np.quantile(abs(residual),.95))
        else:
            model['interface_width']=0.
        return model
    z=np.clip((x-center)/scale,-6,6)
    if not variant.endswith("ridge"):
        width=192
        weights=rng.normal(size=(x.shape[1],width))/np.sqrt(x.shape[1])
        # Three input scales allow both smooth global and localized effects.
        weights*=np.resize([.6,1.8,3.],width)
        bias=(rng.uniform(-np.pi,np.pi,width) if variant.endswith("rff") else rng.normal(0,1,width))
        model.update(projection=weights.tolist(),bias=bias.tolist())
    f=_basis(z,model)*m[:,None]
    # Four rounds of Huber reweighting make the head less sensitive to a few
    # large errors in very bright cells without amplifying near-zero flux.
    sample_weight=np.ones(len(y))
    for _ in range(4):
        a=f.T@(sample_weight[:,None]*f)
        reg=1.5e-5*len(f)
        a.flat[::len(a)+1]+=reg
        coef=np.linalg.solve(a,f.T@(sample_weight*y))
        res=np.abs(f@coef-y)
        width=max(np.quantile(res[m>.1],.54) if np.any(m>.1) else np.median(res),1.e-5)
        sample_weight=1./np.maximum(1.,res/width)
    model['coefficients']=coef.tolist()
    # Learn a two-sided tolerance for the operational xHI=0.5 island
    # threshold on training voxels. Shrink only ambiguous boundary moves.
    interface=np.abs(x[:,0]-.5)<.08
    errors=np.abs(f@coef-y)
    model['interface_width']=float(np.quantile(errors[interface],.95)) if interface.sum()>=32 else 0.
    return model


def raw(model,source,capacity,es_xhi,v2_xhi,redshift,box_len,target):
    prepared=prepare(source,capacity,es_xhi,v2_xhi,redshift,box_len,(model,))
    return raw_from(model,prepared)


def prepare(source,capacity,es_xhi,v2_xhi,redshift,box_len,models):
    """Build the union of column features once when evaluating several heads."""
    names=[model["variant"] for model in models]
    columns=max(len(model["center"]) for model in models)
    features=iter(_descriptors(source,capacity,es_xhi,v2_xhi,redshift,box_len,
                               any(name.startswith("exposure") for name in names),
                               "exposure_wavelet_mlp" in names))
    m=next(features)
    ids=np.flatnonzero((m>1.e-7)&(capacity>source))
    x=np.empty((len(ids),columns),dtype="f4")
    for j,column in enumerate(features):
        x[:,j]=column.ravel()[ids]
    return v2_xhi,ids,m.ravel()[ids],x


def raw_from(model,prepared):
    """Evaluate a spatial head using the prepared input snapshot."""
    v2_xhi,ids,m,x=prepared
    x=x[:,:len(model["center"])]
    result=np.array(v2_xhi,dtype=float,copy=True,order="C")
    for start in range(0,len(ids),32768):
        sl=slice(start,start+32768)
        factor=m[sl]
        if "network" in model:
            delta=np.minimum(1.,5*factor)*local_models._infer(x[sl],model["network"])
        else:
            z=np.clip((x[sl]-model['center'])/model['scale'],-6.,6.)
            delta=factor*(_basis(z,model)@model['coefficients'])
        width=model['interface_width']
        if width>0:
            distance=np.abs(x[sl,0]-.5)+np.maximum(np.abs(delta)-width,0.)
            delta*=np.minimum(1.,distance/width)**2
        result.ravel()[ids[sl]]+=delta
    return result
