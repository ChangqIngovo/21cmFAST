"""Learn a continuous correction to the parent field at fixed neutral inventory."""
from dataclasses import dataclass

import numpy as np
from scipy.ndimage import convolve1d

from research.pc_analytic_emulator.late_campaign.neural_runtime import projection

_SCHEMA = "neutral-spatial-residual-1"
_FEATURES = ("parent", "native_minus_parent", "upper_minus_parent", "parent_neighbours",
             "native_neighbours", "source_per_atom", "log_density", "neutral_mass")
_WIDTH = 16
_BLOCK = 65536


@dataclass
class Observation:
    shape: tuple
    features: np.ndarray
    base: np.ndarray
    upper: np.ndarray
    truth: np.ndarray
    atoms: np.ndarray
    weight: np.ndarray
    mobility: np.ndarray


def _grids(native, source, capacity, z, upper, field):
    x, s, c, u, y = (np.asarray(a, dtype=float) for a in (native, source, capacity, upper, field))
    if (x.ndim != 3 or len(set(x.shape)) != 1 or not x.size or not np.isfinite(z) or z < 0
            or any(a.shape != x.shape or not np.isfinite(a).all() for a in (x, s, c, u, y))
            or np.any((x < 0) | (x > 1) | (s < 0) | (c <= 0) | (u < 0) | (u > 1)
                      | (y < 0) | (y > u + 32*np.finfo(float).eps))):
        raise ValueError("Expected finite coeval fields, positive atom capacities and a bounded parent prediction")
    return x, s, c, u, np.minimum(y, u)


def _context(x, c, y):
    # Redistribute the local neutral atom count with a periodic, normalized 3³ kernel.
    # Each neighbourhood field integrates to the same atom-weighted mass as its input.
    def neighbour_fraction(v):
        counts = c*v
        for axis in range(3):
            counts = convolve1d(counts, (1./3, 1./3, 1./3), axis=axis, mode="wrap")
        return counts / c
    phase = float(np.average(y, weights=c))
    native_mass = float(np.average(x, weights=c))
    inventory_ratio = min(1., phase/native_mass) if native_mass else 0.
    return neighbour_fraction(x), neighbour_fraction(y), np.mean(c), phase, inventory_ratio


def _design(x, s, c, u, y, context, indices):
    xmean, ymean, cmean, phase, ratio = context
    a, b, hi, atoms, photons, nx, nb = [v.ravel()[indices] for v in (x, y, u, c, s, xmean, ymean)]
    # Parent support, adjacent neutral atoms, and native ES evidence scaled to the
    # available inventory allow a pocket to reopen. Their individual integrals
    # are each <= parent mass, so a tiny inventory cannot cause an O(box size)
    # additive correction. Exactly empty neighbourhoods have zero mobility.
    mobility = (1.-phase)*np.minimum(hi, np.maximum.reduce((b, nb, ratio*a, ratio*nx)))
    return np.column_stack((b, a-b, hi-b, np.tanh(nb-b), np.tanh(nx-a),
                            np.tanh(np.log1p(photons/atoms)), np.tanh(np.log(atoms/cmean)),
                            np.full_like(a, phase))), mobility


def observe(native, source, capacity, z, upper, baseline, teacher, *, rng=None):
    """Retain only sampled training cells and their population and loss weights."""
    x, s, c, u, b = _grids(native, source, capacity, z, upper, baseline)
    t = np.asarray(teacher, dtype=float)
    if t.shape != b.shape or not np.isfinite(t).all() or np.any((t < 0) | (t > 1)):
        raise ValueError("Expected an aligned continuous PC teacher field")
    if rng is None:
        rng = np.random.default_rng(9621)
    # Exhausted, partially neutral, missed high, spurious high, correctly high.
    category = ((b > 0.) | (t > 0.)).astype(np.uint8)
    category[(b <= .9) & (t > .9)] = 2
    category[(b > .9) & (t <= .9)] = 3
    category[(b > .9) & (t > .9)] = 4
    selected, population, loss = [], [], []
    for label, limit in enumerate((256, 1536, 384, 384, 512)):
        pool = np.flatnonzero(category == label)
        if not pool.size:
            continue
        indices = rng.choice(pool, limit, replace=False) if pool.size > limit else pool
        weight = np.full(len(indices), pool.size / (b.size * len(indices)))
        selected.append(indices)
        population.append(weight)
        # Add balanced weight on each present type of previously misclassified cell.
        loss.append(weight + (.12 / len(indices) if label in (2, 3) else 0.))
    ix = np.concatenate(selected)
    loss = np.concatenate(loss)
    context = _context(x, c, b)
    design, mobility = _design(x, s, c, u, b, context, ix)
    return Observation(b.shape, design,
                       b.ravel()[ix], u.ravel()[ix], t.ravel()[ix],
                       c.ravel()[ix]*np.concatenate(population), loss/loss.sum(), mobility)


def _raw(params, x, base, mobility):
    w, bias, out, offset = params
    hidden = np.tanh(x @ w + bias)
    delta = np.tanh(hidden @ out + offset)
    return base + mobility*delta, hidden, mobility*(1.-delta*delta)


def _distribute(raw, parent, atoms, upper, mobility, target, *, gradient=False):
    """Hold the local movement bound during the final mass projection as well."""
    lo = np.maximum(0., parent-mobility)
    width = np.minimum(upper, parent+mobility)-lo
    minimum = float(np.average(lo, weights=atoms))
    room = float(np.average(width, weights=atoms))
    gap = target-minimum
    tol = 32*np.finfo(float).eps
    if gap < -tol or gap > room+tol:
        raise ValueError("Target outside the local movement bounds around the supplied parent")
    result = projection.project(np.clip(raw-lo, 0., width), atoms, np.clip(gap, 0., room),
                                width, return_vjp=gradient)
    if gradient:
        field, pullback = result
        return np.minimum(upper, lo + field), pullback
    return np.minimum(upper, lo + result)


def fit(records, *, epochs=14, seed=914):
    """Fit one hidden tanh layer with projected continuous loss on each snapshot's stratified sample."""
    samples = list(records)
    if not samples or epochs < 1 or any(r.shape != samples[0].shape for r in samples):
        raise ValueError("Need training snapshots on a common grid and a positive epoch count")
    rng = np.random.default_rng(seed)
    params = [rng.normal(0, 1/np.sqrt(len(_FEATURES)), (len(_FEATURES), _WIDTH)),
              np.zeros(_WIDTH), np.zeros(_WIDTH), np.zeros(1)]
    first, second = ([np.zeros_like(p) for p in params] for _ in range(2))
    step = 0
    for epoch in range(epochs):
        for index in rng.permutation(len(samples)):
            r = samples[index]
            raw, hidden, derivative = _raw(params, r.features, r.base, r.mobility)
            # Keep the sampled parent inventory. Population weights undo the oversampling
            # in this constraint. Only the continuous loss emphasizes difficult cells.
            inventory = float(np.average(r.base, weights=r.atoms))
            pred, pullback = _distribute(raw, r.base, r.atoms, r.upper, r.mobility,
                                         inventory, gradient=True)
            diff = pred - r.truth
            g = pullback(r.weight*diff/np.hypot(diff, .04)) * ((raw >= 0.) & (raw <= r.upper))
            # Endpoints held fixed by projection still need a gradient to re-open a missed pocket.
            pre = raw - r.truth
            g += .15*r.weight*pre/np.hypot(pre, .04)
            g *= derivative
            back = (g[:, None]*params[2])*(1.-hidden**2)
            grad = (r.features.T @ back, back.sum(axis=0), hidden.T @ g, np.array([g.sum()]))
            step += 1
            rate = .003 / (1. + epoch/epochs)
            for p, m, v, d in zip(params, first, second, grad):
                m *= .9
                m += .1*d
                v *= .999
                v += .001*d*d
                p -= rate*(m/(1.-.9**step))/(np.sqrt(v/(1.-.999**step))+1.e-8)
    return dict(schema=_SCHEMA, shape=list(samples[0].shape), features=list(_FEATURES), width=_WIDTH,
                epochs=int(epochs), seed=int(seed), train_snapshots=len(samples),
                params=[p.tolist() for p in params])


def predict(model, native, source, capacity, z, upper, field, target_mass):
    """Refine the parent allocation and restore the supplied independent budget."""
    x, s, c, u, b = _grids(native, source, capacity, z, upper, field)
    if model.get("schema") != _SCHEMA or model["shape"] != list(b.shape):
        raise ValueError("Spatial fit and grid geometry differ")
    if not np.isfinite(target_mass) or not 0. <= target_mass <= 1.:
        raise ValueError("Neutral mass must be a finite fraction")
    if target_mass == 0. or not np.any(u):
        return projection.project(b, c, target_mass, u)
    # Normally the supplied parent decoder already realized this budget.
    parent_mass = float(np.average(b, weights=c))
    if abs(parent_mass-target_mass) > 8*np.finfo(float).eps*max(parent_mass, target_mass):
        b = projection.project(b, c, target_mass, u)
    params = [np.asarray(p, dtype=float) for p in model["params"]]
    context = _context(x, c, b)
    raw, bounds = np.empty(b.size), np.empty(b.size)
    for start in range(0, b.size, _BLOCK):
        ix = slice(start, start+_BLOCK)
        design, mobility = _design(x, s, c, u, b, context, ix)
        raw[ix] = _raw(params, design, b.ravel()[ix], mobility)[0]
        bounds[ix] = mobility
    return _distribute(raw.reshape(b.shape), b, c, u, bounds.reshape(b.shape), target_mass)
