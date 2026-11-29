"""Supervise a compact recalibration of the frozen ES-to-PC correction."""
import numpy as np
from scipy.ndimage import gaussian_filter

from . import residual_model


SCHEMA = "frozen-es-correction-gain-v1"
# Interpolate coefficients in the *predicted* global neutral fraction.
STAGES = np.array([0., .02, .1, .3, .6, 1.])
N_FEATURES = 8


def _prepare(native, source, capacity, frozen):
    x, photons, atoms = residual_model._arrays(native, source, capacity)
    f = np.asarray(frozen, dtype=np.float64)
    if f.shape != x.shape or not np.isfinite(f).all() or f.min() < 0. or f.max() > 1.:
        raise ValueError("Invalid frozen neutral field")
    delta = f - x
    # The one-cell environment is isotropic and periodic, in the training mesh.
    near = gaussian_filter(delta, 1., mode="wrap")
    q = float(np.sum(f * atoms) / np.sum(atoms))
    return x, f, delta, near, np.tanh(photons / atoms), np.tanh(np.log(atoms / atoms.mean())), q


def _design(fields, ix):
    x, f, delta, near, load, density = (a.ravel()[ix] for a in fields[:-1])
    # Suppress changes at the frozen endpoints. Each term vanishes whenever
    # native and frozen already agree throughout the neighbourhood.
    taper = 4. * f * (1. - f)
    local, environment = taper * delta, taper * near
    return np.column_stack((local, local * (2.*x - 1.), local * (2.*f - 1.),
                            local * load, local * density, environment,
                            environment * (2.*f - 1.), environment * load))


def _stage(q):
    lo = int(np.clip(np.searchsorted(STAGES, q, side="right") - 1, 0, len(STAGES) - 2))
    a = np.clip((q - STAGES[lo]) / (STAGES[lo + 1] - STAGES[lo]), 0., 1.)
    return ((lo, 1.-a), (lo + 1, a))


def fit(samples, *, samples_per_snapshot=65536, seed=423):
    """Fit signed teacher-minus-native corrections with a ridge prior on the frozen gain.

    Samples comprise native xHI, source, capacity, teacher xHI, frozen xHI.
    Each snapshot contributes equally to squared error over the full mesh.
    A reproducible uniform sample limits the cost for large meshes.
    """
    if not isinstance(samples_per_snapshot, (int, np.integer)) or samples_per_snapshot < 1:
        raise ValueError("samples_per_snapshot must be a positive integer")
    rng = np.random.default_rng(seed)
    size = len(STAGES) * N_FEATURES
    gram, rhs = np.zeros((size, size)), np.zeros(size)
    count, shape = 0, None
    for native, source, cap, teacher, frozen in samples:
        fields = _prepare(native, source, cap, frozen)
        x, f, frozen_delta = fields[:3]
        truth = np.asarray(teacher, dtype=np.float64)
        if truth.shape != x.shape or not np.isfinite(truth).all() or truth.min() < 0. or truth.max() > 1.:
            raise ValueError("Invalid teacher neutral field")
        if shape is not None and shape != x.shape:
            raise ValueError("Training grids must use the same geometry")
        shape = x.shape
        n = min(samples_per_snapshot, x.size)
        ix = slice(None) if n == x.size else rng.choice(x.size, n, replace=False)
        basis = _design(fields, ix)
        target = truth.ravel()[ix] - x.ravel()[ix]
        residual = target - frozen_delta.ravel()[ix]
        xy, xx = basis.T @ residual / n, basis.T @ basis / n
        stages = [(slice(k*N_FEATURES, (k+1)*N_FEATURES), w) for k, w in _stage(fields[-1])]
        for i, wi in stages:
            rhs[i] += wi * xy
            for j, wj in stages:
                gram[i, j] += wi * wj * xx
        count += 1
    if count == 0:
        raise ValueError("No training snapshots")
    # Unconstrained or weakly supported directions shrink towards the frozen prediction.
    gram.flat[::size+1] += count * 1.e-6
    beta = np.linalg.solve(gram, rhs).reshape(len(STAGES), N_FEATURES)
    return dict(schema=SCHEMA, shape=list(shape), snapshots=count, weights=beta.tolist())


def predict(model, native_xhi, source, capacity, frozen_xhi, target_mass, *, upper=None):
    """Apply the learned gain and the same physical budget as the frozen parent."""
    fields = _prepare(native_xhi, source, capacity, frozen_xhi)
    if model.get("schema") != SCHEMA or model["shape"] != list(fields[0].shape):
        raise ValueError("Model schema or grid geometry differs from training")
    beta = np.asarray(model["weights"], dtype=np.float64)
    if beta.shape != (len(STAGES), N_FEATURES) or not np.isfinite(beta).all():
        raise ValueError("Invalid frozen-correction gain coefficients")
    weights = sum(w * beta[i] for i, w in _stage(fields[-1]))
    raw = fields[1].copy(order="C")
    for start in range(0, raw.size, 65536):
        ix = slice(start, start + 65536)
        raw.ravel()[ix] += _design(fields, ix) @ weights
    return residual_model.project_mass(raw, capacity, target_mass, upper=upper)
