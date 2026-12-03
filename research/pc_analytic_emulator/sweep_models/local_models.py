"""Local multiscale regressors for the neutral fraction of partially ionized cells."""
import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter

from research.pc_analytic_emulator.late_candidate import local_bound
from research.pc_analytic_emulator.late_neutral import _ShapeInputs, _bounded_mass

_METHODS = ("local_ridge", "local_rff", "local_forest", "local_boost", "local_mlp")


def variants():
    return _METHODS


def _fields(source, atoms, es, neutral, box):
    data = _ShapeInputs(source,atoms,es,neutral,box)
    b = np.asarray(neutral, dtype=np.float32)
    e = np.asarray(es, dtype=np.float32)
    density = data.density.astype(np.float32)
    s = data.source.astype(np.float32)
    local = s / density
    source_log = np.log1p(local)
    # Off-site fluence needed to produce the local neutral fraction in v2.
    dose = np.maximum(1 - b - local,0)
    mobile = np.clip(1-local,0,1)
    support = (b>0).astype(np.float32)
    yield b
    yield e
    yield e-b
    yield np.log(density)
    yield source_log
    yield mobile
    yield dose
    yield dose / np.maximum(mobile,1.e-3)
    yield np.full_like(b,data.base_mean)
    yield np.full_like(b,np.mean(s))
    for radius in (4.,12.,24.):
        sigma = radius / data.dx
        def smooth(field):
            return gaussian_filter(field,sigma,mode="wrap")
        d = smooth(density)
        mean_n = smooth(density*b)/d
        mean_s = smooth(s)/d
        yield mean_n
        yield np.log1p(mean_s)
        yield smooth(support)
        yield np.maximum(0, smooth(density*b*b)/d-mean_n**2)**.5
        yield smooth(density*e)/d-mean_n
        yield smooth(density*dose)/d
    # Axial stencils and gradient alignments resolve narrow, anisotropic fronts.
    for offset in (1,2):
        def neighbours(arr):
            return [np.roll(arr, sign*offset,axis) for axis in range(3) for sign in (-1,1)]
        ns = neighbours(source_log)
        nn = neighbours(b)
        yield np.mean(ns,axis=0)
        yield np.max(ns,axis=0)
        yield np.mean(nn,axis=0)
        yield np.max(nn,axis=0)
        yield np.mean([a*n for a,n in zip(ns,nn)],axis=0)
        gs = [(ns[i]-ns[i+1])*.5 for i in (0,2,4)]
        gn = [(nn[i]-nn[i+1])*.5 for i in (0,2,4)]
        yield sum(a*a for a in gs)**.5
        yield sum(a*a for a in gn)**.5
        yield sum(a*n for a,n in zip(gs,gn))
    yield maximum_filter(b,3,mode="wrap") - b
    yield b-minimum_filter(b,3,mode="wrap")


def _sample(examples):
    rng = np.random.default_rng(119649)
    rows = []
    for source,cap,es,b,truth,z,box in examples:
        data = _ShapeInputs(source,cap,es,b,box)
        target = np.sum(cap*truth,dtype=np.float64) / np.sum(cap,dtype=np.float64)
        offset = data.at_mass(target)
        b = np.asarray(b)
        # The mass is learned separately. Focus the local regression on
        # cells in which residual neutral gas can survive. Retain a sample
        # of dark/ionized cells near fronts to constrain neutral overgrowth.
        live = (b>0) | (np.asarray(truth)>1e-8)
        front = ~live & (maximum_filter(b,3,mode="wrap")>0) & (source < cap)
        ids = []
        for mask,maximum in ((live,18000),(front,3000)):
            pool=np.flatnonzero(mask)
            if len(pool):
                ids.append(rng.choice(pool,min(len(pool),maximum),replace=False))
        if not ids: continue
        idx=np.concatenate(ids)
        x=np.column_stack([np.ravel(v)[idx].astype(np.float32) for v in _fields(source,cap,es,b,box)])
        y=(truth-offset).ravel()[idx]
        rows.append((x,y))
    if not rows:
        raise ValueError("No partially neutral fields for fitting")
    # Cap training cost on a densely sampled high-resolution campaign without
    # dropping an epoch. A deterministic proportional subsample preserves
    # the mixture of neutral and ionized examples in each individual cube.
    total = sum(len(x) for x, _ in rows)
    if total > 120000:
        limited = []
        for x, y in rows:
            keep = rng.choice(len(x), max(1, int(120000 * len(x) / total)), replace=False)
            limited.append((x[keep], y[keep]))
        rows = limited
    return tuple(np.concatenate(k) for k in zip(*rows))


def _norm(x):
    center=np.quantile(x,.5,axis=0)
    scale=np.maximum((np.quantile(x,.95,axis=0)-np.quantile(x,.05,axis=0))*.35,.025)
    return center,scale


def _basis(u,model):
    # Explicit products and smooth random nonlinearities generalize beyond
    # individual terminal leaves without any dedicated runtime dependency.
    parts=[np.ones((len(u),1)),u,u*np.abs(u)]
    if model['kind']=='local_rff':
        parts.append(np.tanh(u @ np.asarray(model['matrix']) + np.asarray(model['bias'])))
    return np.column_stack(parts)


def _linear(x,y,variant):
    center,scale = _norm(x)
    m=dict(kind=variant,center=center.tolist(),scale=scale.tolist())
    if variant=='local_rff':
        rng = np.random.default_rng(542)
        weights=rng.normal(size=(x.shape[1],160))/np.sqrt(x.shape[1])
        m.update(matrix=weights.tolist(),bias=rng.uniform(-1.5,1.5,weights.shape[1]).tolist())
    u=np.clip((x-center)/scale,-5,5)
    mat=_basis(u,m)
    w=np.ones(len(y))
    ridge=.0001
    for _ in range(4):
        gram=mat.T @ (w[:,None]*mat)
        gram.flat[::len(gram)+1] += ridge*np.sum(w)
        coef = np.linalg.solve(gram,mat.T@(w*y))
        # Weighted robust regression retains sensitivity to the coherent
        # residual while limiting the leverage of isolated large errors.
        res=y-mat@coef
        eps=max(float(np.quantile(abs(res),.50)),1.e-5)
        w=1./np.maximum(1.,abs(res)/eps)
    m['coef']=coef.tolist()
    return m


def _mlp(x,y):
    """Two trainable hidden layers, Huber loss and a soft phase boundary loss."""
    center,scale=_norm(x)
    u=np.clip((x-center)/scale,-5,5).astype(np.float32)
    ys=max(float(np.quantile(np.abs(y),.85)),1.e-4)
    target=(y/ys).astype(np.float32)
    rng=np.random.default_rng(3209)
    dims=(u.shape[1],64,32,1)
    params=[]
    for ind,out in zip(dims,dims[1:]):
        params += [(rng.normal(size=(ind,out))*np.sqrt(2/(ind+out))).astype("f4"),np.zeros(out,"f4")]
    params[-2]*=.1
    moments=[np.zeros_like(p) for p in params]
    variances=[np.zeros_like(p) for p in params]
    steps=0
    for epoch in range(55):
        order=rng.permutation(len(x))
        rate=.0015*(.25 + .75*np.cos(epoch/55*np.pi/2)**2)
        for start in range(0,len(x),500):
            ii=order[start:start+500]
            inp=u[ii]
            w1,b1,w2,b2,w3,b3=params
            h1=np.tanh(inp@w1+b1)
            h2=np.tanh(h1@w2+b2)
            pred=(h2@w3+b3).ravel()
            err=pred-target[ii]
            grad=err / np.sqrt(.35**2+err**2)
            # The continuous field loss controls the amplitude. A narrow
            # logistic margin supplies an additional signal for the binary
            # interface on cells close enough to change neutral phase.
            interface=x[ii,0]-.5
            sign=np.sign(interface+ys*target[ii])
            margin=sign*(interface/ys+pred)
            grad-=.35*sign/(1+np.exp(np.clip(margin,-20,20))) * (np.abs(interface)<3*ys)
            dl=grad[:,None]/len(ii)
            d2=(dl@w3.T)*(1-h2*h2)
            d1=(d2@w2.T)*(1-h1*h1)
            grads=(inp.T@d1+1.e-5*w1,d1.sum(axis=0),
                   h1.T@d2+1.e-5*w2,d2.sum(axis=0),h2.T@dl+1.e-5*w3,dl.sum(axis=0))
            steps+=1
            alpha=rate*np.sqrt(1-.999**steps)/(1-.9**steps)
            for j,(p,g) in enumerate(zip(params,grads)):
                moments[j]*=.9
                moments[j]+=.1*g
                variances[j]*=.999
                variances[j]+=.001*g*g
                p-=alpha*moments[j]/(np.sqrt(variances[j])+1.e-7)
    return dict(kind="local_mlp",center=center.tolist(),scale=scale.tolist(),ys=ys,
                layers=[p.tolist() for p in params])


def _bins(x):
    cuts=[np.unique(np.quantile(col,np.arange(1,64)/64)).tolist() for col in x.T]
    return cuts,np.column_stack([np.searchsorted(c,col).astype(np.uint8) for c,col in zip(cuts,x.T)])


def _tree(x,y,idx,rng,depth,cols,minimum,random_splits):
    def descend(ids,remaining):
        yy=y[ids]
        if remaining<=0 or len(ids)<2*minimum:
            return float(np.median(yy))
        best=0.
        split=None
        ys=yy.sum()
        features=rng.choice(x.shape[1],cols,replace=False)
        for j in features:
            col=x[ids,j]
            count=np.cumsum(np.bincount(col,minlength=64))[:-1]
            left_sum=np.cumsum(np.bincount(col,weights=yy,minlength=64))[:-1]
            valid=np.flatnonzero((count>=minimum)&(len(ids)-count>=minimum))
            if not len(valid): continue
            if random_splits and len(valid)>random_splits:
                valid=rng.choice(valid,random_splits,replace=False)
            left=count[valid]; right=len(ids)-left
            scores=left*right/len(ids)*(left_sum[valid]/left - (ys-left_sum[valid])/right)**2
            k=int(np.argmax(scores))
            if scores[k]>best:
                best=float(scores[k]); split=(int(j),int(valid[k]))
        if split is None:
            return float(np.median(yy))
        j,k=split
        mask=x[ids,j]<=k
        return [j,k,descend(ids[mask],remaining-1),descend(ids[~mask],remaining-1)]
    return descend(idx,depth)


def _apply(tree,x,buffer,ids):
    if isinstance(tree,list):
        j,k,left,right=tree
        mask=x[ids,j]<=k
        _apply(left,x,buffer,ids[mask])
        _apply(right,x,buffer,ids[~mask])
    else: buffer[ids]=tree


def _forest(x,y,variant):
    cuts,qx=_bins(x)
    rng=np.random.default_rng(701)
    trees=[]
    boost=variant=='local_boost'
    pred=np.zeros(len(y)); buffer=np.empty(len(y))
    ids=np.arange(len(y))
    total,rate=(60,.11) if boost else (32,1/32)
    for i in range(total):
        subset=rng.choice(ids,min(len(ids),28000 if boost else 16000),replace=False)
        tree=_tree(qx,y-pred if boost else y,subset,rng,4 if boost else 8,16 if boost else 10,24,0 if boost else 5)
        trees.append(tree)
        if boost:
            _apply(tree,qx,buffer,ids)
            pred+=rate*buffer
    return dict(kind=variant,cuts=cuts,trees=trees,rate=rate)


def fit(examples,variant):
    if variant not in variants(): raise ValueError(f"Unknown local surrogate {variant}")
    x,y=_sample(examples)
    model = _fit_data(x, y, variant)
    interface = np.abs(x[:, 0] - .5) < .1
    width = 0.
    if np.count_nonzero(interface) >= 32:
        errors = np.abs(y[interface] - _infer(x[interface], model))
        width = float(np.quantile(errors, .95))
    model["interface_width"] = width
    return model


def _fit_data(x,y,variant):
    if variant in ("local_ridge","local_rff"):
        return _linear(x,y,variant)
    if variant=="local_mlp":
        return _mlp(x,y)
    return _forest(x,y,variant)


def _infer(x,model):
    if model['kind']=='local_mlp':
        center,scale=np.asarray(model['center']),np.asarray(model['scale'])
        w1,b1,w2,b2,w3,b3=(np.asarray(p,dtype="f4") for p in model['layers'])
        result=np.empty(len(x))
        for a in range(0,len(x),16384):
            sub=slice(a,a+16384)
            u=np.clip((x[sub]-center)/scale,-5,5).astype("f4")
            h1=np.tanh(u@w1+b1)
            h2=np.tanh(h1@w2+b2)
            result[sub]=model['ys']*(h2@w3+b3).ravel()
        return result
    if model['kind'] in ('local_ridge','local_rff'):
        center,scale=np.asarray(model['center']),np.asarray(model['scale'])
        result=np.empty(len(x))
        for a in range(0,len(x),16384):
            sub=slice(a,a+16384)
            u=np.clip((x[sub]-center)/scale,-5,5)
            result[sub]=_basis(u,model)@np.asarray(model['coef'])
        return result
    codes=np.column_stack([np.searchsorted(c,v).astype(np.uint8) for c,v in zip(model['cuts'],x.T)])
    pred=np.zeros(len(x)); out=np.empty(len(x)); ids=np.arange(len(x))
    for tree in model['trees']:
        _apply(tree,codes,out,ids)
        pred+=model['rate']*out
    return pred


def raw(model,source,capacity,es_xhi,v2_xhi,redshift,box_len,target):
    data=_ShapeInputs(source,capacity,es_xhi,v2_xhi,box_len)
    field=data.at_mass(target)
    # Only predict at cells with native neutral capacity in or touching an island.
    eligible=(source < capacity) & (maximum_filter(v2_xhi,3,mode="wrap")>0)
    ids=np.flatnonzero(eligible)
    if len(ids):
        x=np.column_stack([v.ravel()[ids] for v in _fields(source,capacity,es_xhi,v2_xhi,box_len)])
        pred=_infer(x,model)
        # The boundary just outside a fully ionized cell has weak support in
        # compressed inputs. Limit spurious large residuals in that regime.
        pred=np.where(v2_xhi.ravel()[ids]>0,pred,.15*np.maximum(0,pred))
        field.ravel()[ids] += pred
    # Estimate classification confidence after normalizing to the predicted
    # (teacher-independent) neutral mass. Keep the v2 fraction in cells where
    # a phase flip is smaller than the fitted local uncertainty. Downstream
    # projection restores any mass moved by this last interface correction.
    width = model.get("interface_width", 0.)
    if width > 0.:
        upper = local_bound(source, capacity, redshift, box_len)
        field = _bounded_mass(field, data.mobility, data.density, upper, target)
        uncertain_flip = ((field >= .5) != (v2_xhi >= .5)) & (np.abs(field - .5) < width)
        field = np.where(uncertain_flip, v2_xhi, field)
    return field
