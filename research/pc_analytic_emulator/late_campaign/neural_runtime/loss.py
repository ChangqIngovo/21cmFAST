"""Continuous correction and low-k brightness-power losses on one periodic coeval."""
from functools import lru_cache

import numpy as np
from scipy import fft


@lru_cache(maxsize=12)
def _modes(n, box_len):
    """Indices in rfftn order, hermitian multiplicities and bin counts in the physical band."""
    stop = min((np.pi / 16.) / (2. * np.pi / box_len), n / 4.)
    coord = np.fft.fftfreq(n) * n
    xy = np.flatnonzero(abs(coord) < stop)
    iz = np.arange(n // 2 + 1)
    x, y, z = np.meshgrid(xy, xy, iz[iz < stop], indexing="ij")
    radius = np.sqrt(coord[x]**2 + coord[y]**2 + z**2)
    keep = (radius > 0.) & (radius < stop)
    ids = np.floor(radius[keep] + .5).astype(int)
    flat = np.ravel_multi_index((x[keep], y[keep], z[keep]), (n, n, n // 2 + 1))
    weight = np.where(z[keep] == 0, 1., 2.)  # the Nyquist plane lies outside this band
    return flat, ids, weight, np.bincount(ids, weights=weight)


def _fields(pred, truth, capacity):
    p, t, cap = (np.asarray(a, dtype=np.float64) for a in (pred, truth, capacity))
    if (p.ndim != 3 or len(set(p.shape)) != 1 or not p.size or p.shape != t.shape or p.shape != cap.shape
            or any(not np.isfinite(a).all() for a in (p, t, cap)) or cap.min() <= 0.
            or t.min() < 0. or t.max() > 1.):
        raise ValueError("Expected aligned, finite cubic fields with positive capacity and physical labels")
    return p, t, cap


def _spectral(p, t, cap, box_len):
    if not np.isfinite(box_len) or box_len <= 0.:
        raise ValueError("Expected positive finite box length in cMpc")
    indices, ids, weights, counts = _modes(len(p), float(box_len))
    if not len(indices) or not np.any(t):
        return 0., np.zeros_like(p)
    density = cap / cap.mean()
    truth_b = density*t
    truth_f = fft.rfftn(truth_b, norm="ortho").ravel()[indices]
    truth_sum = np.bincount(ids, weights * abs(truth_f)**2)
    true_power = np.divide(truth_sum, counts, out=np.zeros_like(counts), where=counts > 0.)
    # Match the teacher-power definition used by the archived Fourier diagnostic.
    defined = (counts > 0.) & (true_power > max(64.*np.finfo(float).eps**2*np.vdot(truth_b, truth_b),
                                                np.finfo(float).tiny))
    if not np.any(defined):
        return 0., np.zeros_like(p)
    predicted_b = density*p
    transformed = fft.rfftn(predicted_b, norm="ortho")
    modes = transformed.ravel()[indices]
    power = np.bincount(ids, weights * abs(modes)**2)[defined] / counts[defined]
    reference = true_power[defined]
    # Small training floors keep log-power and mean normalization finite near saturation.
    # The separate shell acceptance test uses unregularized physical power ratios.
    floor = 1.e-12 + .01 * reference
    q, qref = predicted_b.mean(), truth_b.mean()
    qscale = q*q + 1.e-12
    ratio = (qref*qref + 1.e-12) / qscale
    raw = np.log((power + floor) / (reference + floor))
    normalized = np.log((ratio*power + floor) / (reference + floor))
    err = np.concatenate((raw, normalized))
    value = float(np.mean(err**2 / (1. + np.hypot(1., err))))
    d_raw = raw / np.hypot(1., raw) / (power + floor) / len(err)
    d_norm = normalized / np.hypot(1., normalized) / (ratio*power + floor) / len(err)
    slopes = np.zeros_like(counts)
    slopes[defined] = (d_raw + ratio*d_norm) / counts[defined]
    dq = (-2.*q/qscale) * np.sum(ratio*power*d_norm)
    # irfftn reconstructs conjugate modes with their multiplicities, including the z=0 plane.
    adjoint = np.zeros_like(transformed, order="C")
    adjoint.ravel()[indices] = slopes[ids] * modes
    db = 2.*fft.irfftn(adjoint, s=p.shape, norm="ortho")
    return value, density * (db + dq / p.size)


def power_loss_and_grad(pred, truth, capacity, *, box_len=256.):
    """Mean pseudo-Huber loss of log raw and mean-normalized low-k shell power ratios."""
    return _spectral(*_fields(pred, truth, capacity), box_len)


def loss_and_grad(pred, truth, capacity, *, box_len=256., spectral_weight=.04, core_weight=2.):
    """Objective and derivative with respect to xHI, one equal-weight observation per snapshot.

    The cell error equals the error in the signed native-to-PC correction. A
    continuous weight increases sensitivity to highly neutral cells. The 1%
    floor on the volume-averaged eighth moment caps the weight on sparse peaks.
    """
    p, t, cap = _fields(pred, truth, capacity)
    if not all(np.isfinite(w) and w >= 0. for w in (spectral_weight, core_weight)):
        raise ValueError("Loss weights must be finite and non-negative")
    tail = t**8
    w = 1. + core_weight*tail / max(.01, tail.mean())
    w /= w.sum()
    diff = p-t
    radius = np.hypot(.03, diff)
    value = float(np.sum(w*diff**2/(radius+.03)))
    grad = w*diff/radius
    if spectral_weight:
        shell_loss, shell_grad = _spectral(p, t, cap, box_len)
        value += spectral_weight*shell_loss
        grad += spectral_weight*shell_grad
    return value, grad
