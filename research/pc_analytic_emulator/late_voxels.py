"""Robust spatial residual for the last neutral islands in coeval fields.

Small regression trees see native source/density, ES, v2 and their periodic
neighborhoods. In each terminal region, a weighted median estimates the
remaining per-voxel error of the mass-matched baseline. This targets absolute
error in the field and limits the influence of rare, extreme residuals.
"""

import numpy as np
from scipy.ndimage import gaussian_filter

from .late_neutral import _ShapeInputs


def _features(data):
    b, es, d, s = data.base, data.es, data.density, data.source
    yield b
    yield es
    yield es-b
    yield np.log(d)
    yield np.log1p(s/d)
    yield np.full_like(d,data.base_mean)
    for radius in (4., 12., 32.):
        sigma = radius / data.dx
        local_density = gaussian_filter(d,sigma,mode="wrap")
        neutral = gaussian_filter(d*b,sigma,mode="wrap") / local_density
        yield neutral
        yield gaussian_filter(d*(es-b),sigma,mode="wrap") / local_density
        yield np.log1p(gaussian_filter(s,sigma,mode="wrap")/local_density)
        yield gaussian_filter((b>0).astype(float),sigma,mode="wrap")


def _weighted_median(y, w):
    idx = np.argsort(y)
    cum = np.cumsum(w[idx])
    return float(y[idx[np.searchsorted(cum, cum[-1]/2)]])


def _fit_tree(x, y, w, minimum, max_depth):
    """Histogram splits using robust clipped residuals, median-valued leaves."""
    def node(ii, level):
        yy, ww = y[ii], w[ii]
        if len(ii) >= 2*minimum and level < max_depth:
            robust = np.clip(yy, -limit, limit)
            best, split = 0., None
            w_sum = ww.sum()
            y_sum = np.sum(ww*robust)
            for j in range(x.shape[1]):
                col = x[ii,j]
                counts = np.bincount(col,minlength=64).cumsum()[:-1]
                weight = np.bincount(col,weights=ww,minlength=64).cumsum()[:-1]
                total = np.bincount(col,weights=ww*robust,minlength=64).cumsum()[:-1]
                keep = (counts>=minimum) & (len(ii)-counts>=minimum)
                if not keep.any():
                    continue
                right_w = w_sum-weight
                right_y = y_sum-total
                idx = np.flatnonzero(keep)
                scores = (weight[idx]*right_w[idx]/w_sum
                          * (total[idx]/weight[idx]-right_y[idx]/right_w[idx])**2)
                k = int(np.argmax(scores))
                if scores[k] > best:
                    best, split = float(scores[k]), (j, int(idx[k]))
            if split is not None:
                j, k = split
                mask = x[ii,j] <= k
                return [j, k, node(ii[mask],level+1), node(ii[~mask],level+1)]
        return _weighted_median(yy,ww)
    nonzero=np.abs(y[y!=0])
    limit=float(np.percentile(nonzero,95)) if nonzero.size else 0.
    return node(np.arange(len(y)),0)


def _apply(tree, x, leaves, ids):
    if not isinstance(tree,list):
        leaves[ids]=tree
        return
    j,k,left,right=tree
    take=x[ids,j]<=k
    _apply(left,x,leaves,ids[take])
    _apply(right,x,leaves,ids[~take])


class VoxelFit:
    def __init__(self, max_voxels=16384, seed=50113):
        self.limit=int(max_voxels)
        self.rng=np.random.default_rng(seed)
        self.rows=[]

    def add(self, source, capacity, es, base, teacher, box_len):
        data=_ShapeInputs(source,capacity,es,base,box_len)
        y=np.asarray(teacher,dtype=float)
        if y.shape!=data.base.shape or not np.isfinite(y).all() or np.min(y)<0 or np.max(y)>1:
            raise ValueError("Expected finite paired teacher fractions")
        if not np.any(y) or np.all(y==1):
            return
        target=float(np.sum(y*data.density)/data.density.sum())
        residual=y-data.at_mass(target)
        active=(data.base>0)|(data.es>0)|(y>0)
        ids,weights=[],[]
        for keep, fraction in ((active,.8),(~active,.2)):
            indices=np.flatnonzero(keep)
            if not indices.size:
                continue
            count=min(len(indices),max(1,int(self.limit*fraction)))
            chosen=self.rng.choice(indices,count,replace=False)
            ids.append(chosen)
            weights.append(np.full(count, len(indices)/(count*y.size)))
        sample=np.concatenate(ids)
        features=np.column_stack([v.ravel()[sample].astype("f4") for v in _features(data)])
        self.rows.append((features,residual.ravel()[sample],np.concatenate(weights)))

    def fit(self, *, trees=40, depth=4, rate=.12):
        if not self.rows:
            raise ValueError("No partially ionized training snapshots")
        features, y, w = [np.concatenate(a) for a in zip(*self.rows)]
        edges=[np.unique(np.quantile(col,np.arange(1,64)/64)).tolist() for col in features.T]
        x=np.column_stack([np.searchsorted(e,col,side="left").astype("u1") for e,col in zip(edges,features.T)])
        pred=np.zeros_like(y)
        ids=np.arange(len(y))
        model=[]
        for _ in range(trees):
            tree=_fit_tree(x,y-pred,w,max(16,len(y)//4096),depth)
            update=np.empty_like(y)
            _apply(tree,x,update,ids)
            if not np.any(update):
                break
            pred+=rate*update
            model.append(tree)
        # Near the operational neutral-island interface, damp label changes
        # smaller than the observed residual spread. Large, well-resolved
        # moves and updates away from the interface retain their amplitude.
        near = np.abs(features[:,0] - .5) < .1
        width = 0.
        if near.sum() >= 32:
            errors = np.abs(y[near]-pred[near])
            order = np.argsort(errors)
            weights = np.cumsum(w[near][order])
            width = float(errors[order[np.searchsorted(weights,.95*weights[-1])]])
        return dict(kind="neutral_voxel_residual_1",edges=edges,trees=model,rate=rate,
                    interface_width=width)


def voxel_delta(model, source, capacity, es, base, box_len):
    data=_ShapeInputs(source,capacity,es,base,box_len)
    if model["kind"]!="neutral_voxel_residual_1":
        raise ValueError("Unrecognized local neutral-fraction regressor")
    edges=model["edges"]
    x=np.empty((data.base.size,len(edges)),dtype="u1")
    for i,v in enumerate(_features(data)):
        x[:,i]=np.searchsorted(edges[i],v.astype("f4").ravel(),side="left")
    ids=np.arange(len(x))
    prediction=np.zeros(len(x))
    update=np.empty_like(prediction)
    for tree in model["trees"]:
        _apply(tree,x,update,ids)
        prediction+=model["rate"]*update
    prediction = prediction.reshape(data.base.shape)
    width = model["interface_width"]
    if width > 0:
        distance = np.abs(data.base-.5) + np.maximum(np.abs(prediction)-width,0.)
        prediction *= np.minimum(1.,distance/width)**2
    return prediction
