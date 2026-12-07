"""Periodic multiscale convolutional residuals for partially neutral coeval fields."""
import numpy as np
from scipy import fft


def variants():
    return ("wavelet_ridge", "wavelet_neural", "wavelet_mlp", "scattering_mlp", "spectral_conv")


def _channels(source, capacity, es, base, box, scattering=False):
    """Isotropic band information plus invariant products of spatial gradients."""
    n = len(base)
    density = np.asarray(capacity, dtype=np.float32) / np.mean(capacity, dtype=float)
    load = np.asarray(source, dtype=np.float32) / np.mean(capacity, dtype=float)
    base, es = np.asarray(base, np.float32), np.asarray(es, np.float32)
    abundance = float(np.mean(density*base))
    ion_reserve = np.tanh((load-density)/density)
    deficit = np.maximum(density-load, 0)
    core = np.sqrt(base)
    fields = [base, es, density, load, deficit, ion_reserve, core]
    for val in (base, core, es, es-base, np.log(density), np.log1p(load/density),
                deficit, np.full_like(base, abundance)):
        yield val
    freq = fft.fftfreq(n, d=box/n).astype(np.float32) * (2*np.pi)
    last = fft.rfftfreq(n, d=box/n).astype(np.float32) * (2*np.pi)
    k2 = freq[:,None,None]**2 + freq[None,:,None]**2 + last[None,None,:]**2
    # Filters at fixed physical length retain the same meaning when the grid changes.
    spectra = [fft.rfftn(a) for a in fields]
    if scattering:
        # The monopole alone cannot distinguish a shielded pocket from one
        # exposed along a single line of sight. A second convolution observes
        # the strength and alignment of sub-filter density and source structure.
        extra = [fft.rfftn(a) for a in (density*density,load*load,density*load,
                                        base*base,base*load, np.abs(load-density))]
    for rad in (4., 8., 16., 32.):
        kernel = np.exp(-.5*rad**2*k2)
        smooth = [fft.irfftn(a*kernel,s=base.shape).real for a in spectra]
        for val, low in zip(fields, smooth):
            yield val-low
        yield smooth[3]/np.maximum(smooth[2],.01)
        yield smooth[6]**2-smooth[0]
        if scattering:
            second = [fft.irfftn(a*kernel,s=base.shape).real for a in extra]
            for j,i,k in ((0,2,2),(1,3,3),(2,2,3),(3,0,0),(4,0,3)):
                yield second[j] - smooth[i]*smooth[k]
            # Nonlinear response of a local photon surplus after smoothing.
            yield second[5] - np.abs(smooth[3]-smooth[2])
        if rad in (8.,16.):
            grads = []
            for low in (smooth[0],smooth[2],smooth[3]):
                grads.append([(np.roll(low,1,i)-np.roll(low,-1,i))*(.5*rad*n/box)
                              for i in range(3)])
            for ia,ib in ((0,0),(1,1),(2,2),(0,1),(0,2),(1,2)):
                yield sum(a*b for a,b in zip(grads[ia],grads[ib]))


def _support(base):
    # Suppress extrapolation in ionized interiors. Finite neighboring neutral
    # gas gives these cells a small learned correction at island boundaries.
    local = sum(np.roll(base,s,axis=i) for s in (-1,1) for i in range(3)) / 6.
    return np.sqrt(np.maximum(base,0.)) + .03*local


def _matrix(sample, indices, scattering=False):
    source, cap, es, base, box = sample
    return np.column_stack([f.ravel()[indices].astype(np.float32, copy=False)
                            for f in _channels(source,cap,es,base,box,scattering)])


def _training(examples, scattering, limit=10000):
    rng = np.random.default_rng(16391)
    columns, values, weights = [], [], []
    for src, cap, es, base, truth, z, box in examples:
        mobility = _support(base).ravel()
        eligible = np.flatnonzero(mobility>0)
        if not len(eligible):
            continue
        # Sample active cells separately to retain rare neutral islands.
        groups = (eligible[base.ravel()[eligible]>0], eligible[base.ravel()[eligible]==0])
        selected, inv_sampling = [], []
        for group, frac in zip(groups,(.85,.15)):
            if len(group):
                take = min(len(group), int(limit*frac))
                selected.extend(rng.choice(group,take,replace=False))
                inv_sampling.extend([len(group)/take]*take)
        idx = np.asarray(selected,dtype=int)
        columns.append(_matrix((src,cap,es,base,box),idx,scattering))
        values.append(((truth-base).ravel()[idx]/np.maximum(mobility[idx],.03)).astype(np.float32))
        weights.append((np.asarray(inv_sampling)*mobility[idx]).astype(np.float32))
    if not columns:
        raise ValueError("No partially neutral fields to fit")
    return np.vstack(columns), np.concatenate(values), np.concatenate(weights)


def _standardized(x, center, scale):
    return np.clip((x-center)/scale,-5.,5.)


def _design(x, model):
    random = model["random"]
    if random is None:
        h = []
    else:
        h = [np.tanh(x @ np.asarray(random["projection"], dtype=np.float32)
                     +np.asarray(random["bias"],dtype=np.float32))]
    return np.column_stack([np.ones(len(x),dtype=np.float32), x, *h])


def _ridge(d, target, weight, penalty):
    # Use double precision only for the small normal matrix and factorization.
    norm = max(1.,weight.sum())
    ww = (weight/norm).astype(np.float32)
    mat = np.asarray(d.T @ (ww[:,None]*d),dtype=float)
    mat.flat[::mat.shape[0]+1] += penalty
    return np.linalg.solve(mat,d.T @ (ww*target))


def fit(examples, variant):
    """Return JSON weights. Learners share filters, samples and target normalization."""
    if variant not in variants():
        raise ValueError("Unknown wavelet operator")
    if variant == "spectral_conv":
        return _fit_spectral(examples)
    x, target, weight = _training(examples,variant=="scattering_mlp")
    center = np.average(x,axis=0,weights=weight)
    scale = np.maximum(np.sqrt(np.average((x-center)**2,axis=0,weights=weight)),.003)
    x = _standardized(x,center,scale)
    unit = max(np.average(abs(target),weights=weight),1.e-7)
    target = np.clip(target/unit,-30,30)
    model = dict(kind=variant,center=center.tolist(),scale=scale.tolist(),unit=float(unit),random=None)
    if variant.endswith("_mlp"):
        model.update(_train_mlp(x,target,weight,variant))
        return model
    if variant == "wavelet_neural":
        rng=np.random.default_rng(230011)
        projection = rng.normal(0,1.3/np.sqrt(x.shape[1]),(x.shape[1],160)).astype(np.float32)
        bias=rng.uniform(-1.,1.,projection.shape[1]).astype(np.float32)
        model["random"]=dict(projection=projection.tolist(),bias=bias.tolist())
    d = _design(x, model)
    adjusted = weight.copy()
    penalty = .00024
    for _ in range(3):
        coeff = _ridge(d,target,adjusted,penalty).astype(np.float32)
        adjusted = weight/np.maximum(.65,abs(d@coeff-target))
    model["coefficients"]=coeff.tolist()
    return model


def _train_mlp(x,target,w,variant):
    """Small tanh network trained with a smooth absolute-error objective and Adam."""
    rnd=np.random.default_rng(27923)
    hidden=(96,48) if variant=="scattering_mlp" else (64,32)
    epochs=80 if variant=="scattering_mlp" else 24
    sizes=(x.shape[1],*hidden,1)
    weights=[rnd.normal(0,np.sqrt(1/a),(a,b)).astype(np.float32) for a,b in zip(sizes[:-1],sizes[1:])]
    biases=[np.zeros(s,dtype=np.float32) for s in sizes[1:]]
    params=[*weights,*biases]
    m,v=([np.zeros_like(a) for a in params] for _ in range(2))
    t=0
    for epoch in range(epochs):
        order=rnd.permutation(len(x))
        rate=.0025 * (1.-.85*epoch/(epochs-1))
        for i in range(0,len(x),512):
            ix=order[i:i+512]
            a=np.tanh(x[ix] @ weights[0]+biases[0])
            b=np.tanh(a @ weights[1]+biases[1])
            error=(b @ weights[2]+biases[2]).ravel()-target[ix]
            g=((w[ix]/max(w[ix].sum(),1.e-8))*error/np.sqrt(.25**2+error**2))[:,None]
            gb=(g @ weights[2].T)*(1.-b*b)
            ga=(gb @ weights[1].T)*(1.-a*a)
            derivs=[x[ix].T@ga,a.T@gb,b.T@g,ga.sum(0),gb.sum(0),g.sum(0)]
            t+=1
            for j,(p,d) in enumerate(zip(params,derivs)):
                m[j]=.9*m[j]+.1*d
                v[j]=.999*v[j]+.001*d*d
                p-=rate*np.sqrt(1.-.999**t)/(1.-.9**t)*m[j]/(np.sqrt(v[j])+1.e-8)
    return dict(layers=[[a.tolist(),b.tolist()] for a,b in zip(weights,biases)])


def raw(model, source, capacity, es_xhi, v2_xhi, redshift, box_len, target):
    """Return the proposed neutral field before the shared physical projection."""
    base=np.asarray(v2_xhi)
    if model["kind"] == "spectral_conv":
        return _operator_raw(model,source,capacity,es_xhi,base,box_len)
    mob=_support(base).ravel()
    ids=np.flatnonzero(mob>0)
    if not len(ids):
        return base.copy()
    features=_matrix((source,capacity,es_xhi,base,box_len),ids,model["kind"]=="scattering_mlp")
    center,scale=(np.asarray(model[key],dtype=np.float32) for key in ("center","scale"))
    out=base.astype(float,copy=True).ravel()
    for start in range(0,len(ids),32768):
        sl=slice(start,start+32768)
        x=_standardized(features[sl],center,scale)
        if model["kind"].endswith("_mlp"):
            for i,(w,b) in enumerate(model["layers"]):
                x=x @ np.asarray(w,np.float32)+np.asarray(b,np.float32)
                if i<2:
                    x=np.tanh(x)
            y=x.ravel()
        else:
            y=_design(x,model) @ np.asarray(model["coefficients"],np.float32)
        ix=ids[sl]
        out[ix] += model["unit"]*mob[ix]*y
    return out.reshape(base.shape)


def _lift_inputs(src,cap,es,base):
    density=np.asarray(cap,np.float32)/np.mean(cap)
    load=np.asarray(src,np.float32)/np.mean(cap)
    base=np.asarray(base,np.float32)
    return np.stack((base,np.sqrt(base),es,np.log(density),np.log1p(load/density),
                     np.minimum(load/density,1.),
                     np.maximum(0.,1.-base-load/density),
                     np.full_like(base,np.mean(base*density)),
                     np.full_like(base,np.mean(load))),axis=-1).astype(np.float32)


def _radial_kernels(n,dx):
    a=fft.fftfreq(n,d=dx).astype(np.float32)*(2*np.pi)
    b=fft.rfftfreq(n,d=dx).astype(np.float32)*(2*np.pi)
    k2=a[:,None,None]**2+a[None,:,None]**2+b[None,None,:]**2
    return [np.exp(-.5*r*r*k2)[...,None] for r in (4.,12.)]


def _radial_field(h,kernels):
    spectrum=fft.rfftn(h,axes=(0,1,2))
    smooth=[fft.irfftn(spectrum*g,axes=(0,1,2),s=h.shape[:3]) for g in kernels]
    return [h,*smooth]


def _operator_patches(examples):
    """Cropped large meshes keep the true physical cell spacing and a loss-free halo."""
    rng=np.random.default_rng(9913)
    for src,cap,es,base,truth,z,box in examples:
        n=len(src)
        size=min(n,32)
        dx=box/n
        props=_lift_inputs(src,cap,es,base)
        mobility=_support(base)
        active=np.flatnonzero(base>0)
        if not len(active):
            continue
        centers=rng.choice(active, min(3,len(active)), replace=False) if size<n else [0]
        for ix in centers:
            if size==n:
                mask=mobility>0
                yield props,mobility,(truth-base).astype(np.float32),mask,dx
                continue
            xyz=np.unravel_index(ix,base.shape)
            axes=[(p+np.arange(-size//2,size//2))%n for p in xyz]
            crop=np.ix_(*axes)
            inner=np.zeros((size,)*3,dtype=bool)
            margin=min(size//4,max(2,int(np.ceil(12./dx))))
            inner[margin:-margin,margin:-margin,margin:-margin]=True
            yield props[crop],mobility[crop],(truth[crop]-base[crop]).astype(np.float32),inner,dx


def _fit_spectral(examples):
    rng=np.random.default_rng(19333)
    patches=list(_operator_patches(examples))
    if not patches:
        raise ValueError("No partly neutral training patches")
    all_x=np.concatenate([x.reshape(-1,x.shape[-1])[::16] for x,*_ in patches])
    center=all_x.mean(0)
    scale=np.maximum(all_x.std(0),.008)
    pos=[abs(e[m & (g>0)]).mean() for x,g,e,m,dx in patches if np.any(m & (g>0))]
    unit=max(np.mean(pos),1e-7)
    c=8
    extra=24
    dims=[(len(center),c),(len(center)+3*c,extra),(extra,1)]
    w=[rng.normal(0,1./np.sqrt(a),(a,b)).astype(np.float32) for a,b in dims]
    b=[np.zeros(n,np.float32) for _,n in dims]
    params=[*w,*b]
    m,v=([np.zeros_like(p) for p in params] for _ in range(2))
    patches=[(_standardized(x,center,scale),g.astype(np.float32),e/unit,mask,
              _radial_kernels(len(e),dx)) for x,g,e,mask,dx in patches]
    steps=0
    # One full-field adjoint for each fitted snapshot/patch and pass.
    for epoch in range(48):
        for i in rng.permutation(len(patches)):
            x,g,y,mask,kernels=patches[i]
            lift=np.tanh(x@w[0]+b[0])
            f=np.concatenate([x,*_radial_field(lift,kernels)],axis=-1)
            fl=f.reshape(-1,f.shape[-1]); mask=mask.ravel()
            keep=np.flatnonzero(mask & (g.ravel()>0))
            if len(keep)>8192:
                keep=rng.choice(keep,8192,replace=False)
            if not len(keep):
                continue
            dense=np.tanh(fl[keep]@w[1]+b[1])
            gm=g.ravel()[keep]
            err=((dense@w[2]+b[2])[:,0]*gm-y.ravel()[keep])
            adj=((err/np.sqrt(.3**2+err**2))*gm/len(keep))[:,None]
            head=(adj@w[2].T)*(1-dense*dense)
            gf=np.zeros((*x.shape[:3],3*c),dtype=np.float32)
            gf.reshape(-1,3*c)[keep]=head@w[1][x.shape[-1]:].T
            gl=np.array(gf[...,:c],copy=True)
            spec=sum(fft.rfftn(gf[...,(j+1)*c:(j+2)*c],axes=(0,1,2))*filt
                     for j,filt in enumerate(kernels))
            gl+=fft.irfftn(spec,axes=(0,1,2),s=x.shape[:3])
            gl=(gl*(1-lift*lift)).reshape(-1,c)
            ds=[x.reshape(-1,x.shape[-1]).T@gl,fl[keep].T@head,dense.T@adj,
                gl.sum(0),head.sum(0),adj.sum(0)]
            steps+=1
            lr=.007*(1.-.8*epoch/47)*np.sqrt(1.-.999**steps)/(1.-.9**steps)
            for j,(p,d) in enumerate(zip(params,ds)):
                m[j]=.9*m[j]+.1*d
                v[j]=.999*v[j]+.001*d*d
                p-=lr*m[j]/(np.sqrt(v[j])+1.e-8)
    return dict(kind="spectral_conv", center=center.tolist(), scale=scale.tolist(),
                unit=float(unit), weights=[p.tolist() for p in w], biases=[p.tolist() for p in b])


def _operator_raw(model,src,cap,es,base,box):
    w=[np.asarray(a,np.float32) for a in model["weights"]]
    b=[np.asarray(a,np.float32) for a in model["biases"]]
    x=_standardized(_lift_inputs(src,cap,es,base),np.asarray(model["center"],np.float32),
                    np.asarray(model["scale"],np.float32))
    lifted=np.tanh(x@w[0]+b[0])
    c=lifted.shape[-1]
    # Accumulate the pointwise pre-activation a channel at a time. Large
    # production grids avoid concatenating all smoothed hidden fields.
    h=x@w[1][:x.shape[-1]]+b[1]
    kernels=_radial_kernels(len(base),box/len(base))
    for j in range(c):
        parts=_radial_field(lifted[...,j,None],kernels)
        for k,p in enumerate(parts):
            coeff=w[1][x.shape[-1]+k*c+j]
            for start in range(0,len(h),8):
                h[start:start+8]+=p[start:start+8]*coeff
    return base+_support(base)*model["unit"]*(np.tanh(h)@w[2]+b[2])[...,0]
