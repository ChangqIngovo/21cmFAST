"""Native-to-PC residual network with a periodic source-exposure encoder.

A deterministic angular encoder feeds a learned dose correction and a shared
pointwise MLP. All spatial readouts and hidden weights are fitted anew.
"""
import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import least_squares

from . import arrival_readout, loss


_WIDTHS = (13, 24, 16, 1)
_BLOCK = 32768
_SCHEMA = "native-neural-field-4"


def _native(native, source, capacity, z, upper, box):
    x, s, c, u = (np.asarray(a, dtype=np.float64) for a in (native, source, capacity, upper))
    if (x.ndim != 3 or len(set(x.shape)) != 1 or len(x)<8 or x.shape != s.shape or
            x.shape != c.shape or x.shape != u.shape or
            any(not np.isfinite(a).all() for a in (x, s, c, u)) or
            x.min()<0 or x.max()>1 or u.min()<0 or u.max()>1 or s.min()<0 or c.min()<=0 or
            not np.isfinite(z) or z<0 or not np.isfinite(box) or box<=0):
        raise ValueError("Invalid native grid, redshift or local bounds")
    return x, s, c, u


def exposure(source, capacity):
    """Encode the native angular radiation geometry once for both learned heads."""
    from .encoder import exposure as build
    return build(source, capacity, depth=16)


def _context(s, c, context):
    return exposure(s,c) if context is None else context


def _encode(x, s, c, z, u, box, context=None):
    load, near, far, arrival, escape = _context(s,c,context)
    if (any(np.shape(a)!=x.shape or not np.isfinite(a).all() for a in (load,near,far,arrival))
            or not np.isfinite(escape)):
        raise ValueError("Invalid native angular features")
    density = c/c.mean()
    front = np.clip(1. - load - near - far, -.12, 1.)
    prior = np.minimum(front, u)
    gate = .15*np.minimum(1., near + far)
    channels = (2*x-1., 2*u-1., np.tanh(np.log(density)), np.log1p(load),
                np.log1p(near), np.log1p(far), arrival,
                front, gaussian_filter(front, 0.8, mode="wrap")-front,
                gaussian_filter(x, 1.5, mode="wrap")-x,
                np.log1p(gaussian_filter(np.maximum(s-c,0.), .8, mode="wrap")/c),
                np.log1p(s.sum()/c.sum()), np.log1p(z)-2.)
    features = np.empty((x.size, len(channels)), dtype=np.float32)
    for j, field in enumerate(channels):
        features[:,j] = np.clip(np.asarray(field).ravel(), -8., 8.)
    # The signed correction is (prior - native) plus the learned exposure term.
    return features, prior.ravel().astype(np.float32), gate.ravel().astype(np.float32)


def _continue(s, c, arrival):
    from .encoder import exposure_features
    return exposure_features(s,c,depth=16,onset=arrival)[1:4]


def _refinement(s, c, u, context):
    load, near, far, onset, _ = context
    front = 1.-load-near-far
    q = np.average(np.clip(front,0.,u),weights=c)
    strength = min(1., max(0., (.06-q)/.04))
    if q==0. or strength==0.:
        return None
    later_near, later_far, later_onset = _continue(s,c,onset)
    # A small positive and negative extension of the neutral front lets the
    # learned correction close false pockets and recover missed cells.
    ix = np.flatnonzero((u>0.) & (front>-.5))
    if not ix.size:
        return None
    n, f = near.ravel()[ix], far.ravel()[ix]
    jac = np.column_stack((n, f, n-later_near.ravel()[ix], f-later_far.ravel()[ix]))
    high = np.flatnonzero((front>.67) & (u>0.))
    description = None
    if high.size:
        from .chronology import arrival_features
        base, design = arrival_features(s,c,later_onset,high)
        description = high, base, design, strength
    return ix, jac.astype(np.float32), front.ravel()[ix], strength, description


def _fit_dose(samples):
    if not samples:
        return np.zeros(4)
    def residual(w):
        return np.concatenate([weight*(np.clip(front+basis@w,0.,u)-y)
                               for basis,front,u,y,weight in samples]+[5.e-5*w])
    def jacobian(w):
        def derivative(basis,front,u,weight):
            val = front+basis@w
            return (weight*((val>0.) & (val<u)))[:,None]*basis
        return np.vstack([derivative(b,front,u,wgt) for b,front,u,y,wgt in samples]+[5.e-5*np.eye(4)])
    return least_squares(residual,np.zeros(4),jac=jacobian,max_nfev=80).x


def _apply_dose(encoded, refinement, dose):
    if refinement is None:
        return
    ix, basis, front, strength, _ = refinement
    features, prior, gate = encoded
    prior[ix] = np.maximum(-.12, front+strength*(basis@dose))
    gate *= (1.-.96*strength)


def _initialize(rng):
    params = []
    for a,b in zip(_WIDTHS, _WIDTHS[1:]):
        scale = (.002 if b==1 else (2./(a+b))**.5)
        params += [rng.normal(0.,scale,(a,b)).astype(np.float32), np.zeros(b,np.float32)]
    return params


def _forward(params, features):
    w1,b1,w2,b2,w3,b3 = params
    h1 = np.tanh(features @ w1+b1)
    h2 = np.tanh(h1 @ w2+b2)
    return (h2 @ w3+b3)[:,0], (features,h1,h2)


def _backward(params, cache, g):
    x,h1,h2 = cache
    g3 = g.astype(np.float32)[:,None]
    g2 = (g3 @ params[4].T)*(1.-h2*h2)
    g1 = (g2 @ params[2].T)*(1.-h1*h1)
    return [x.T @ g1, g1.sum(0), h1.T @ g2, g2.sum(0), h2.T @ g3, g3.sum(0)]


def _field(params, encoded, upper):
    features, prior, gate = encoded
    raw = np.empty(prior.size, dtype=np.float64)
    for start in range(0, raw.size, _BLOCK):
        ix = slice(start,start+_BLOCK)
        delta, _ = _forward(params, features[ix])
        raw[ix] = prior[ix].astype(np.float64) + gate[ix]*delta
    return raw, np.clip(raw.reshape(upper.shape), 0., upper)


def _sample(rng, truth, prior, size):
    # Draw from the full grid and oversample rare active or high-neutral cells.
    # Inverse draw probabilities preserve the continuous per-snapshot objective.
    probability = 1. + 2.*truth**8/max(np.mean(truth**8), 1.e-4)
    probability += .6*np.abs(truth-prior)/max(np.mean(np.abs(truth-prior)), 1.e-3)
    probability /= probability.sum()
    count = min(size, len(probability))
    if count==len(probability):
        return np.arange(count), np.ones(count)
    idx = rng.choice(len(truth),size=count,replace=True,p=probability)
    return idx, 1./(len(truth)*probability[idx])


def fit(samples, *, box_len=256., epochs=45, seed=741, budget_model=None,
        samples_per_snapshot=4096, spectral_epochs=2, exposure_fn=None):
    """Fit on aligned (native xHI, source, capacity, z, local upper, teacher xHI).

    Spatial minibatches and complete-box updates visit all supplied redshifts.
    Supplying a native budget head includes its deployment projection in full-box
    supervision. The caller assigns train/evaluation membership by seed.
    """
    if min(epochs, samples_per_snapshot)<1 or spectral_epochs<1:
        raise ValueError("Spatial and spectral training require positive update counts")
    rng = np.random.default_rng(seed)
    params = _initialize(rng)
    cached, refinements, dose_samples, shape = [], [], [], None
    for x,s,c,z,u,y in samples() if callable(samples) else samples:
        x,s,c,u = _native(x,s,c,z,u,box_len)
        y = np.asarray(y,dtype=np.float64)
        if (y.shape!=x.shape or not np.isfinite(y).all() or y.min()<0 or y.max()>1
                or shape is not None and shape!=x.shape):
            raise ValueError("Invalid teacher field or mixed training resolution")
        shape = x.shape
        context = exposure(s,c) if exposure_fn is None else exposure_fn(s,c)
        encoded = _encode(x,s,c,z,u,box_len,context)
        refine = _refinement(s,c,u,context)
        refinements.append(refine)
        if refine is not None:
            ix, basis, front, strength, _ = refine
            select = np.flatnonzero((y.ravel()[ix]>0.) | (front>-.06))
            if select.size>8192:
                select = rng.choice(select,8192,replace=False)
            if select.size:
                ids = ix[select]
                truth = y.ravel()[ids]
                wt = np.sqrt(c.ravel()[ids]/c.mean())*strength
                wt /= max(np.sqrt(np.mean(truth**2)),.05)*np.sqrt(len(ids))
                dose_samples.append((basis[select],front[select],u.ravel()[ids],truth,wt))
        target = None
        if budget_model is not None:
            from . import budget
            target = budget.predict(budget_model,x,s,c,z,u,exposure=context)[0]
        cached.append((encoded,u,y,c,target))
    if not cached:
        raise ValueError("Provide at least one training snapshot")
    dose = _fit_dose(dose_samples)
    arrival = arrival_readout.fit((refine[-1] if refine is not None else None, entry[2])
                                  for refine, entry in zip(refinements, cached))
    for i,refine in enumerate(refinements):
        encoded,u,y,c,target = cached[i]
        _apply_dose(encoded,refine,dose)
        flat = y.ravel()
        ix, importance = _sample(rng,flat,np.clip(encoded[1],0.,u.ravel()),samples_per_snapshot)
        w = importance * (1.+2.*flat[ix]**8/max(.01, np.mean(flat**8)))
        w /= w.sum()
        local = tuple(a[ix] for a in encoded)+(u.ravel()[ix],flat[ix],w)
        description = None if refine is None else refine[-1]
        anchor = arrival_readout.anchors(description,arrival,u)
        cached[i] = (encoded,u,y,c,target,anchor,local)
    del dose_samples, refinements
    first = [np.zeros_like(a) for a in params]
    second = [np.zeros_like(a) for a in params]
    steps = 0

    def update(grad, lr):
        nonlocal steps
        steps += 1
        scale = min(1., 2./max(1.e-12,float(np.sqrt(sum(np.vdot(a,a) for a in grad)))))
        for p, m, v, g in zip(params, first, second, grad):
            g = scale*g
            m *= .9
            m += .1*g
            v *= .999
            v += .001*g*g
            p -= lr*(m/(1.-.9**steps))/(np.sqrt(v/(1.-.999**steps))+1.e-8)

    spatial_history = []
    for epoch in range(epochs):
        errors = []
        for i in rng.permutation(len(cached)):
            features, prior, gate, upper, truth, w = cached[i][-1]
            delta, cache = _forward(params,features)
            raw = prior + gate*delta
            diff = np.clip(raw,0.,upper)-truth
            # The auxiliary pre-clipping loss gives an update to falsely saturated cells.
            interior = (raw>=0.) & (raw<=upper)
            aux = np.where(((raw<0.) & (truth>0.)) | ((raw>upper) & (truth<upper)), raw-truth, 0.)
            grad = gate*w*(interior*diff/np.hypot(.03,diff)+.06*aux/np.hypot(.03,aux))
            update(_backward(params,cache,grad), .0025/(1.+2.*epoch/epochs))
            errors.append(float(np.sum(w*(np.hypot(.03,diff)-.03+.06*(np.hypot(.03,aux)-.03)))))
        spatial_history.append(float(np.mean(errors)))
    fourier_history = []
    for epoch in range(spectral_epochs):
        values = []
        # Accumulate equal weight for each snapshot before updating. This
        # prevents the rarest endpoint from determining a complete refinement pass.
        grad = [np.zeros_like(p) for p in params]
        for i in rng.permutation(len(cached)):
            encoded,u,y,c,target,anchor,_ = cached[i]
            raw, bounded = _field(params, encoded,u)
            field, pullback = arrival_readout.distribute(bounded,c,target,u,anchor,return_vjp=True)
            value, g = loss.loss_and_grad(field,y,c,box_len=box_len)
            if pullback is not None:
                g = pullback(g)
            g = g.ravel()*encoded[2]*((raw>=0.) & (raw<=u.ravel()))
            for start in range(0,raw.size,_BLOCK):
                ix = slice(start,start+_BLOCK)
                _, cache = _forward(params,encoded[0][ix])
                for total, a in zip(grad,_backward(params,cache,g[ix])):
                    total += a/len(cached)
            values.append(value)
        update(grad, .0005)
        fourier_history.append(float(np.mean(values)))
    return dict(schema=_SCHEMA, shape=list(shape), box_len=float(box_len),
                params=[p.tolist() for p in params], seed=int(seed), training_snapshots=len(cached),
                dose_skip=dose.tolist(), arrival_weights=None if arrival is None else arrival.tolist(),
                widths=list(_WIDTHS), trainable_parameters=4+(len(arrival) if arrival is not None else 0)+sum(p.size for p in params),
                spatial_loss=spatial_history, full_box_loss=fourier_history,
                samples_per_snapshot=int(samples_per_snapshot), projected_training=budget_model is not None)


def predict(model, native, source, capacity, z, upper, *, box_len=256., exposure=None, target=None):
    x,s,c,u = _native(native,source,capacity,z,upper,box_len)
    if (model.get("schema")!=_SCHEMA or list(x.shape)!=model["shape"]
            or model["box_len"]!=box_len):
        raise ValueError("Mismatch in field model, geometry or box length")
    params = [np.asarray(a,dtype=np.float32) for a in model["params"]]
    if not np.any(u):
        return np.zeros_like(u)
    context = _context(s,c,exposure)
    encoded = _encode(x,s,c,z,u,box_len,context)
    refinement = _refinement(s,c,u,context)
    _apply_dose(encoded,refinement,np.asarray(model["dose_skip"]))
    raw = _field(params,encoded,u)[1]
    description = None if refinement is None else refinement[-1]
    anchor = arrival_readout.anchors(description,model["arrival_weights"],u)
    return arrival_readout.distribute(raw,c,target,u,anchor)
