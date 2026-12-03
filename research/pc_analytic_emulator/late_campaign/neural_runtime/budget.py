"""Learn a box-wide neutral inventory from a fixed directional photon exposure.

A two-input thin-plate radial basis network adjusts the distant dose before
taking the positive local deficit. The mass and reserve are computed before,
and independently of, the spatial neural decoder's prediction.
"""
import numpy as np
from scipy.optimize import brentq, least_squares


_SCHEMA = "native-angular-neural-budget-1"
_MAX_UNITS = 24


def _snapshot(native, source, capacity, z, upper):
    x, s, c, u = [np.asarray(a, dtype=np.float64) for a in (native, source, capacity, upper)]
    if (x.ndim != 3 or x.size == 0 or len(set(x.shape)) != 1 or
            any(a.shape != x.shape or not np.isfinite(a).all() for a in (s, c, x, u)) or
            np.any(c <= 0) or np.any(s < 0) or np.any((x < 0) | (x > 1)) or
            np.any((u < 0) | (u > 1)) or not np.isfinite(z) or z < 0):
        raise ValueError("Expected finite physical native fields on a common cubic mesh")
    atoms = np.sum(c, dtype=np.longdouble)
    photons = np.sum(s, dtype=np.longdouble)
    lower = max(np.longdouble(0), 1 - photons / atoms)
    ceiling = np.sum(c*u, dtype=np.longdouble) / atoms
    if lower > ceiling + 32*np.finfo(float).eps:
        raise ValueError("Native photon count violates the local absorption bound")
    features = np.array([float(photons/atoms), np.mean(s > c)])
    return s, c, u, features, (atoms, photons, min(lower, ceiling), ceiling)


def _doses(s, c, exposure):
    if exposure is None:
        from .encoder import exposure as encode
        exposure = encode(s, c)
    load, near, far, _, _ = exposure
    if any(np.shape(a) != c.shape or not np.isfinite(a).all() or np.any(a < 0)
           for a in (load, near, far)):
        raise ValueError("Invalid per-atom exposure on the native grid")
    return 1.-load-near-far, far


def _gain_target(base, far, c, u, atoms, target):
    def mass(g):
        return float(np.sum(c*np.clip(base + g*far, 0., u), dtype=np.longdouble)/atoms)
    initial = mass(0.)
    if np.isclose(initial, target, rtol=1.e-10, atol=1.e-12):
        return 0.
    # A fractional correction of +1 removes the entire distant dose.
    left, right = -1., 1.
    lo, hi = mass(left), mass(right)
    if hi-lo < 1.e-14:
        return 0.
    if target <= lo:
        return left
    if target >= hi:
        return right
    return brentq(lambda g: mass(g)-target, left, right, xtol=1.e-12)


def _radial(x, centers):
    dx = x[:, None, :] - centers[None, :, :]
    radius2 = np.einsum("nij,nij->ni", dx, dx)
    log = np.log(np.maximum(radius2, np.finfo(float).tiny))
    return .5*radius2*log, dx, log


def _select_centers(x):
    unique = np.unique(x, axis=0)
    if len(unique) <= _MAX_UNITS:
        return unique
    chosen = [int(np.argmin(unique[:, 0]))]
    distance = np.full(len(unique), np.inf)
    for _ in range(1, _MAX_UNITS):
        delta = unique - unique[chosen[-1]]
        distance = np.minimum(distance, np.sum(delta*delta, axis=1))
        chosen.append(int(np.argmax(distance)))
    return unique[chosen]


def _fit_network(features, targets):
    origin = np.min(features, axis=0)
    span = np.maximum(np.ptp(features, axis=0), 1.e-3)
    x = (features-origin)/span
    initial_centers = _select_centers(x)
    units = len(initial_centers)
    phi, _, _ = _radial(x, initial_centers)
    affine = np.column_stack((np.ones(len(x)), x))
    basis = np.column_stack((phi, affine))
    # Thin-plate affine moment conditions and curvature penalty initialize a
    # smooth interpolant. Full column-rank is not required for uniform cubes.
    polynomial = np.column_stack((np.ones(units), initial_centers))
    moments = np.column_stack((polynomial.T, np.zeros((3,3))))
    if len(x) == units and np.unique(x, axis=0).shape[0] == units:
        eps = 1.e-6*np.all(x[:, None, :] == initial_centers[None, :, :], axis=2)
        basis[:, :units] += eps
    else:
        ridge = np.column_stack((1.e-4*np.eye(units), np.zeros((units, 3))))
        basis = np.vstack((basis, ridge))
        targets = np.r_[targets, np.zeros(units)]
    weights = np.linalg.lstsq(np.vstack((basis, moments)), np.r_[targets, np.zeros(3)], rcond=1.e-12)[0]
    targets = targets[:len(x)]
    # Jointly fit all centers and output weights to the supervised gain. The
    # center penalty fixes the coordinate scale and limits sparse-tail drift.
    start = np.r_[.9*weights, initial_centers.ravel()]
    anchor = np.r_[weights, initial_centers.ravel()]
    penalty = np.r_[np.full(units+3, .003), np.full(2*units, .1)]
    def residual(p):
        centers = p[units+3:].reshape(-1,2)
        radial, _, _ = _radial(x, centers)
        return np.r_[radial @ p[:units] + affine @ p[units:units+3] - targets,
                     penalty*(p-anchor)]
    def jacobian(p):
        radial, dx, log = _radial(x, p[units+3:].reshape(-1,2))
        grad_c = -p[None,:units,None]*(log+1.)[:,:,None]*dx
        return np.vstack((np.column_stack((radial, affine, grad_c.reshape(len(x), -1))),
                          np.diag(penalty)))
    sol = least_squares(residual, start, jac=jacobian, max_nfev=200)
    if not np.isfinite(sol.x).all():
        raise ArithmeticError("Non-finite inventory network weights")
    return dict(origin=origin.tolist(), span=span.tolist(), centers=sol.x[units+3:].reshape(-1,2).tolist(),
                weights=sol.x[:units+3].tolist())


def fit(samples, *, exposure_fn=None):
    """Fit a fresh neural inventory using one streaming pass over paired cubes."""
    features, gains, zero_proxy = [], [], []
    shape = None
    for native, source, cap, z, upper, teacher in samples() if callable(samples) else samples:
        s, c, u, f, (atoms, photons, lower, ceiling) = _snapshot(native, source, cap, z, upper)
        y = np.asarray(teacher, dtype=np.float64)
        if (y.shape != c.shape or not np.isfinite(y).all() or np.any((y < 0) | (y > 1)) or
                (shape is not None and shape != y.shape)):
            raise ValueError("Training geometry or teacher neutral fractions are invalid")
        shape = y.shape
        target = float(np.sum(c*y, dtype=np.longdouble)/atoms)
        if target < lower-1.e-12 or target > ceiling+1.e-12:
            raise ValueError("Teacher inventory outside the native photon bounds")
        gain = 0.
        if photons > 0 and ceiling > 0:
            base, far = _doses(s, c, None if exposure_fn is None else exposure_fn(s, c))
            gain = _gain_target(base, far, c, u, atoms, target)
            if lower == 0 and not np.any(np.minimum(base, u) > 0):
                zero_proxy.append(target)
        features.append(f)
        gains.append(gain)
    if shape is None:
        raise ValueError("Empty budget training set")
    # Only training labels on a nontrivial local upper bound authorize exact
    # exhaustion of an unresolved pocket. Contradictory live labels veto it.
    terminal = bool(zero_proxy and max(zero_proxy) == 0.)
    fallback = max(zero_proxy, default=0.) or 1.e-8
    result = _fit_network(np.asarray(features), np.asarray(gains))
    return dict(schema=_SCHEMA, shape=list(shape), training_snapshots=len(features),
                terminal=terminal, unresolved_mass=float(fallback), **result)


def predict(model, native, source, capacity, z, upper, *, exposure=None):
    """Return a bounded mass fraction and an independent unabsorbed photon count."""
    if model.get("schema") != _SCHEMA or model["shape"] != list(np.shape(native)):
        raise ValueError("Budget model does not match the native geometry")
    s, c, u, f, (atoms, photons, lower, ceiling) = _snapshot(native, source, capacity, z, upper)
    if photons == 0:
        return 1., 0.
    if ceiling == 0:
        return 0., float(max(0., photons-atoms))
    base, far = _doses(s, c, exposure)
    x = np.clip((f-np.asarray(model["origin"]))/np.asarray(model["span"]), 0., 1.)
    radial, _, _ = _radial(x[None,:], np.asarray(model["centers"]))
    w = np.asarray(model["weights"])
    gain = np.clip((radial @ w[:-3])[0] + w[-3] + x @ w[-2:], -1., 1.)
    q = np.sum(c*np.clip(base+gain*far, 0., u), dtype=np.longdouble)/atoms
    if q == 0 and lower == 0 and (not model["terminal"] or np.any(np.minimum(base, u) > 0)):
        q = model["unresolved_mass"]
    q = np.clip(q, lower, ceiling)
    reserve = np.clip(atoms*(q-lower) if photons < atoms else photons-atoms+atoms*q, 0., photons)
    return float(q), float(reserve)
