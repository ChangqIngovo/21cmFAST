"""Learn the spatial distribution of residual neutral hydrogen from paired cubes.

The shape head fits Fourier *coefficients* of the density-weighted neutral
field as well as voxels. Each real-space feature moves neutral atoms between
cells at fixed total neutral mass. A separate, inference-time budget supplies
the mass; an optional upper bound enforces absorption by the local source.
"""

from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter


RADII_CMPC = (4.0, 16.0)
FEATURES = (
    "base", "ES", "base_front", "log_density", "local_source_contrast",
    "base_4", "ES_4", "source_contrast_4", "density_4",
    "base_16", "ES_16", "source_contrast_16", "density_16",
)
LOW_K = np.pi / 16  # cMpc^-1; the original L256 large-scale acceptance band
MODEL_KIND = "neutral_spatial_residual_v1"


def _cube(array, shape=None):
    x = np.asarray(array, dtype=np.float64)
    if (x.ndim != 3 or len(set(x.shape)) != 1 or x.shape[0] < 2
            or (shape is not None and x.shape != shape) or not np.isfinite(x).all()):
        raise ValueError("Expected a finite cube on the common grid")
    return x


def _fraction(array, shape):
    x = _cube(array, shape)
    if np.min(x) < 0 or np.max(x) > 1:
        raise ValueError("Neutral fractions and bounds must be in [0, 1]")
    return x


def _weighted_mean(x, weights):
    return np.sum(x * weights, dtype=np.float64) / np.sum(weights, dtype=np.float64)


class _ShapeInputs:
    def __init__(self, source, capacity, es, base, box_len):
        cap = _cube(capacity)
        src = _cube(source, cap.shape)
        if (np.min(cap) <= 0 or np.min(src) < 0 or not np.isfinite(box_len)
                or box_len <= 0):
            raise ValueError("Positive capacities and box length, nonnegative sources required")
        self.base = _fraction(base, cap.shape)
        self.es = _fraction(es, cap.shape)
        self.box_len = float(box_len)
        self.density = cap / cap.mean()
        self.source = src / cap.mean()
        self.dx = self.box_len / len(cap)
        self.base_mean = _weighted_mean(self.base, self.density)
        # Give partially ionized cells the largest adjustment. A small amount
        # of support near neutral islands permits shifts of an island boundary.
        # The positive floor also allows an independently predicted nonzero
        # neutral mass when the baseline field is identically zero.
        self.mobility = (np.sqrt(self.base * (1. - self.base))
                         + .01 * self.smooth(self.base, RADII_CMPC[0]) + 1.e-5)
        self.mobile_atoms = self.mobility * self.density
        self.mobile_mean = self.mobile_atoms.mean() / self.density.mean()

    def smooth(self, x, radius):
        return gaussian_filter(x, radius / self.dx, mode="wrap")

    def directions(self):
        def features():
            d = self.density
            yield self.base
            yield self.es
            yield self.base * (1 - self.base)
            yield np.log(d)
            yield (self.source - d) / (self.source + d)
            for radius in RADII_CMPC:
                d_smoothed = self.smooth(d, radius)
                yield self.smooth(self.base * d, radius) / d_smoothed
                yield self.smooth(self.es * d, radius) / d_smoothed
                s_smoothed = self.smooth(self.source, radius)
                yield (s_smoothed - d_smoothed) / (s_smoothed + d_smoothed)
                yield np.log(d_smoothed)
        for feature in features():
            yield self.mobility * (feature - _weighted_mean(feature, self.mobile_atoms))

    def at_mass(self, target):
        return self.base + (target - self.base_mean) * self.mobility / self.mobile_mean


def _fft_shells(shape, box_len):
    n = shape[0]
    a = np.fft.fftfreq(n) * n
    c = np.fft.rfftfreq(n) * n
    r = np.sqrt(a[:,None,None]**2 + a[None,:,None]**2 + c[None,None,:]**2)
    mask = (r > 0) & (r < min(n/2, LOW_K * box_len / (2*np.pi)))
    shell = np.floor(r[mask] + .5).astype(int)
    # Hermitian partners omitted by rFFT, except for the two real-FFT planes.
    h = np.full(len(c), 2.)
    h[0] = 1.
    if n % 2 == 0:
        h[-1] = 1.
    multiplicity = np.broadcast_to(h, r.shape)[mask]
    return mask, shell, multiplicity


def _normal_equations(x, y, weights):
    weighted = x * weights[:,None]
    return (x.conj().T @ weighted).real, (weighted.conj().T @ y).real


class SpatialFit:
    """Accumulate equal-snapshot losses without retaining training cubes.

    The per-shell loss is the squared error of the complex brightness modes
    divided by teacher power in that shell. The voxel loss is computed on
    neutral fractions and normalized by their variance. A zero-variance
    brightness target has no useful Fourier
    shape label. Voxel sampling caps memory while all resolved low-k modes
    participate. No stochastic sampling is performed at inference.
    """

    def __init__(self, max_voxels=65536, random_seed=1829):
        if int(max_voxels) < 1:
            raise ValueError("Expected at least one sampled voxel")
        self.max_voxels = int(max_voxels)
        self.rng = np.random.default_rng(random_seed)
        n = len(FEATURES)
        self.gram = np.zeros((2,n,n))
        self.rhs = np.zeros((2,n))
        self.counts = np.zeros(2, dtype=int)

    def add(self, source, capacity, native_es_xHI, baseline_xHI, teacher_xHI, box_len, upper=None):
        data = _ShapeInputs(source, capacity, native_es_xHI, baseline_xHI, box_len)
        teacher = _fraction(teacher_xHI, data.base.shape)
        if not np.any(teacher) or np.all(teacher == 1):
            return
        target_mass = _weighted_mean(teacher, data.density)
        brightness = data.density * teacher
        if not np.var(brightness):
            return
        fraction_residual = teacher - data.at_mass(target_mass)
        residual = data.density * fraction_residual
        size = data.base.size
        idx = (self.rng.choice(size, self.max_voxels, replace=False)
               if size > self.max_voxels else slice(None))
        mask, shell, h = _fft_shells(data.base.shape, box_len)
        n_terms = len(FEATURES)
        voxels = np.empty((min(size, self.max_voxels), n_terms))
        modes = np.empty((len(shell), n_terms), dtype=complex)
        for j, direction in enumerate(data.directions()):
            voxels[:,j] = direction.ravel()[idx]
            modes[:,j] = np.fft.rfftn(direction * data.density)[mask]
        available = (np.ones(len(voxels), dtype=bool) if upper is None
                     else _fraction(upper, teacher.shape).ravel()[idx] > 0)
        variance = np.var(teacher)
        if variance > 0 and available.any():
            vweights = available.astype(float) / (variance * np.count_nonzero(available))
            gram, rhs = _normal_equations(voxels, fraction_residual.ravel()[idx], vweights)
            self.gram[0] += gram
            self.rhs[0] += rhs
            self.counts[0] += 1
        if not len(shell):
            return
        teacher_modes = np.fft.rfftn(brightness)[mask]
        shell_energy = np.bincount(shell, weights=h * abs(teacher_modes)**2)
        valid = shell_energy > max(shell_energy.max()*1e-12, np.finfo(float).tiny)
        if np.any(valid):
            weights = np.divide(h, shell_energy[shell] * valid.sum(),
                                out=np.zeros_like(h), where=valid[shell])
            gram, rhs = _normal_equations(modes, np.fft.rfftn(residual)[mask], weights)
            self.gram[1] += gram
            self.rhs[1] += rhs
            self.counts[1] += 1

    def fit(self, ridge=1e-3, lowk_weight=1.0):
        """Return plain JSON parameters. Fit callers reserve seeds for validation."""
        if self.counts[0] == 0:
            raise ValueError("The training split contains no nontrivial neutral shape")
        if not np.isfinite([ridge,lowk_weight]).all() or ridge <= 0 or lowk_weight < 0:
            raise ValueError("Positive ridge and nonnegative Fourier weight required")
        gram = self.gram[0] / self.counts[0]
        rhs = self.rhs[0] / self.counts[0]
        if self.counts[1]:
            gram += lowk_weight * self.gram[1] / self.counts[1]
            rhs += lowk_weight * self.rhs[1] / self.counts[1]
        scale = np.sqrt(np.maximum(np.diag(gram), 0.))
        active = scale > np.sqrt(np.finfo(float).eps) * scale.max()
        weights = np.zeros(len(scale))
        if active.any():
            s = scale[active]
            matrix = gram[np.ix_(active,active)] / (s[:,None] * s[None,:])
            matrix.flat[::len(matrix)+1] += ridge
            weights[active] = np.linalg.solve(matrix, rhs[active]/s) / s
        if not np.isfinite(weights).all():
            raise FloatingPointError("Nonfinite fit in the neutral shape head")
        return dict(kind=MODEL_KIND, features=list(FEATURES), weights=weights.tolist(),
                    ridge=float(ridge), lowk_weight=float(lowk_weight),
                    voxel_snapshots=int(self.counts[0]), fourier_snapshots=int(self.counts[1]))


def _bounded_mass(raw, mobility, density, upper, target):
    """Project by a monotone scalar shift with a bounded final roundoff repair."""
    bound = _weighted_mean(upper, density)
    if target > bound + 16*np.finfo(float).eps:
        raise ValueError("Predicted neutral mass exceeds the supplied local upper bounds")
    if target == 0:
        return np.zeros_like(raw)
    if target >= bound:
        return upper.copy()
    lo = np.min(-raw / mobility)
    hi = np.max((upper-raw) / mobility)
    shift = float(np.clip(0., lo, hi))
    mean_density = density.mean()
    for _ in range(64):
        neutral = np.clip(raw + shift*mobility, 0., upper)
        actual = np.mean(density*neutral)/mean_density
        if abs(actual-target) <= 8*np.finfo(float).eps * target:
            return neutral
        if actual < target:
            lo = shift
        else:
            hi = shift
        free = (neutral > 0) & (neutral < upper)
        slope = np.mean(density*mobility*free)/mean_density
        proposal = shift + (target-actual)/slope if slope else np.nan
        shift = float(proposal if lo < proposal < hi else .5*(lo+hi))
    # If the requested count is smaller than an ulp in the latent shift,
    # a convex interpolation to the relevant bound achieves the last bits.
    if actual > target:
        return neutral * (target / actual)
    return neutral + (upper - neutral) * ((target - actual) / (bound - actual))


def redistribute(spatial, source, capacity, native_es_xHI, baseline_xHI, box_len,
                 target_neutral_mass=None, upper=None, voxel=None):
    """Infer the neutral fraction; target_neutral_mass is mass *fraction*."""
    if spatial.get("kind") != MODEL_KIND or spatial.get("features") != list(FEATURES):
        raise ValueError("Unsupported neutral shape model")
    weights = np.asarray(spatial["weights"], dtype=float)
    if weights.shape != (len(FEATURES),) or not np.isfinite(weights).all():
        raise ValueError("Invalid neutral shape coefficients")
    data = _ShapeInputs(source, capacity, native_es_xHI, baseline_xHI, box_len)
    target = data.base_mean if target_neutral_mass is None else float(target_neutral_mass)
    if not np.isfinite(target) or not 0 <= target <= 1:
        raise ValueError("Neutral mass fraction must be in [0,1]")
    bound = np.ones_like(data.base) if upper is None else _fraction(upper, data.base.shape)
    if target == 0:
        return np.zeros_like(data.base)
    raw = data.at_mass(target)
    if voxel is not None:
        # Blend the learned local median and the signed low-k response before
        # the common local-capacity and global-budget projection.
        raw += .75 * _cube(voxel, raw.shape)
        weights = .25 * weights
    for weight, direction in zip(weights, data.directions()):
        raw += weight * direction
    result = _bounded_mass(raw, data.mobility, data.density, bound, target)
    if (not np.isfinite(result).all() or np.min(result) < 0 or np.any(result > bound)
            or abs(_weighted_mean(result, data.density) - target) > 3e-14):
        raise FloatingPointError("Neutral redistribution failed its mass or local-bound audit")
    return result
