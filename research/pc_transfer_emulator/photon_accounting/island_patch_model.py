"""A periodic multi-scale patch decoder with a differentiable neutral-mass constraint."""

from collections.abc import Iterable, Iterator

import numpy as np
from scipy.ndimage import gaussian_filter, maximum_filter, minimum_filter
from scipy.optimize import minimize
from scipy.special import expit, logit

from research.pc_analytic_emulator.late_candidate import local_bound
from research.pc_transfer_emulator.dose_network import network

from . import island_emulator as baseline
from .angular_mask_geometry import _periodic_labels
from .island_score import _links
from .pretraining_audit import SPLITS

_SCHEMA = "pc-patch-spectrum-v1"
_WIDTH = 24
_PATCH = 16
_BLOCK = 32768


def _channels(
    p: np.ndarray, s: np.ndarray, c: np.ndarray, upper: np.ndarray
) -> Iterator[np.ndarray]:
    """Pool periodic source, density and frozen-field patches with cubic symmetry."""
    c = c / c.mean()
    s = s / np.mean(s) if s.max() else np.zeros_like(s)
    yield p
    yield upper
    yield np.log(c)
    yield np.log1p(s)
    yield np.log1p(s / c)
    for sigma in (0.65, 1.25, 2.5, 4.0):

        def smooth(field: np.ndarray, scale: float = sigma) -> np.ndarray:
            return gaussian_filter(field, scale, mode="wrap")

        mean = smooth(p)
        yield mean
        yield np.sqrt(np.maximum(0.0, smooth(p * p) - mean * mean))
        yield np.log1p(smooth(s))
        yield np.log(smooth(c))
    # Directional variation of the near source budget and the depth of a neutral
    # pocket distinguish islands at similar mean exposure. Average over axes.
    for distance in (1, 2):
        for field in (p, np.log1p(s)):
            pairs = [
                (np.roll(field, distance, axis=i), np.roll(field, -distance, axis=i))
                for i in range(3)
            ]
            curvature = np.stack([a + b - 2.0 * field for a, b in pairs])
            gradient = np.stack([a - b for a, b in pairs])
            yield np.max(curvature, axis=0)
            yield np.min(curvature, axis=0)
            yield np.sqrt(np.mean(gradient**2, axis=0))
    for span in (3, 5):
        yield minimum_filter(p, size=span, mode="wrap")
        yield maximum_filter(p, size=span, mode="wrap")
    near = np.stack([np.roll(p, v, axis=k) for v in (-1, 1) for k in range(3)])
    yield near.mean(axis=0)
    yield near.std(axis=0)
    yield near.min(axis=0)
    yield near.max(axis=0)


def _ids(n: int, seed: int) -> np.ndarray:
    if n <= _PATCH:
        return np.arange(n**3)
    rng = np.random.default_rng(int(seed))
    offsets = np.indices((_PATCH,) * 3).reshape(3, -1)
    ids = [
        np.ravel_multi_index((start[:, None] + offsets) % n, (n,) * 3)
        for start in rng.integers(0, n, (4, 3))
    ]
    return np.concatenate(ids)


def _mass(
    logits: np.ndarray, upper: np.ndarray, weights: np.ndarray, target: float
) -> np.ndarray:
    """Find a common logit shift, retaining each nonzero cell's local upper bound."""
    if target <= 0:
        return np.zeros_like(upper)
    # A rounded sum of normalized weights can exceed unity by one ulp.
    # A zero photon budget requires the exactly neutral endpoint.
    if target >= min(1.0, np.dot(weights, upper)):
        return upper.copy()
    offset = 0.0
    low, high = -float(logits.max()) - 75.0, -float(logits.min()) + 75.0
    for _ in range(70):
        frac = expit(logits + offset)
        delta = np.dot(weights, upper * frac) - target
        if abs(delta) <= 2.0e-15 * max(min(target, 1.0 - target), 1.0e-14):
            break
        if delta < 0.0:
            low = offset
        else:
            high = offset
        slope = np.dot(weights, upper * frac * (1.0 - frac))
        trial = offset - delta / slope if slope else np.inf
        offset = trial if low < trial < high else 0.5 * (low + high)
    return upper * expit(logits + offset)


def _fft_setup(n: int, cropped: bool) -> tuple:
    axis = np.fft.fftfreq(n) * n
    i, j, k = np.ix_(axis, axis, axis)
    shells = np.floor(np.sqrt(i * i + j * j + k * k) + 0.5).astype(int)
    mask = (shells > 0) & (shells + 0.5 <= n / 4)
    if cropped:
        w = np.hanning(n)
        window = w[:, None, None] * w[None, :, None] * w[None, None, :]
    else:
        window = np.ones((n,) * 3)
    return shells[mask] - 1, mask, window


def _transform(field: np.ndarray, geom: tuple) -> tuple:
    labels, mask, window = geom
    mean = np.sum(field * window) / window.sum()
    ft = np.fft.fftn((field - mean) * window, norm="ortho")
    power = np.bincount(labels, weights=np.abs(ft[mask]) ** 2)
    return ft, power


def _spectral(field: np.ndarray, target_powers: list, geom: tuple) -> tuple:
    """Penalty and derivative of log shell powers, conserving spatial phase in the field loss."""
    labels, mask, window = geom
    scale = 1.0 / len(target_powers)
    grad = np.zeros_like(field)
    total = 0.0
    for i, (b, target) in enumerate(
        zip(field.reshape((-1, *window.shape)), target_powers, strict=True)
    ):
        if not target.size or target.max() <= 1.0e-20:
            continue
        ft, power = _transform(b, geom)
        floor = max(target.max() * 1.0e-4, 1.0e-18)
        ratio = np.log((power + floor) / (target + floor))
        total += scale * np.mean(ratio**2)
        multiplier = np.zeros_like(ft)
        multiplier[mask] = (
            ft[mask] * (4.0 * scale / len(target) * ratio / (power + floor))[labels]
        )
        dx = np.fft.ifftn(multiplier, norm="ortho").real * window
        dx -= window * (dx.sum() / window.sum())
        grad.reshape((-1, *window.shape))[i] = dx
    return total, grad


def _unpack(theta: np.ndarray, width: int) -> tuple:
    n = width * _WIDTH
    return theta[:n].reshape(width, _WIDTH), theta[n : n + _WIDTH], theta[n + _WIDTH :]


def fit(
    samples: Iterable[tuple],
    *,
    redshift: float = 6.5,
    box_len: float = 256.0,
    training_seeds: Iterable[int] | None = None,
) -> dict:
    """Fit a bounded patch decoder to training fields and primary-band powers.

    Parameters
    ----------
    samples : iterable
        Training tuples (seed, native source, capacity, frozen xHI, frozen
        reserve, finer-angle xHI, coarser-angle xHI).
    redshift, box_len : float
        Coeval redshift and comoving box length in Mpc.
    training_seeds : iterable of int, optional
        Allowed initial conditions. Defaults to the preregistered Gadi training split.

    Returns
    -------
    dict
        JSON-serializable patch decoder, photon reserve coefficients and geometry.
    """
    permitted = set(SPLITS["train"] if training_seeds is None else training_seeds)
    seen, groups, geometry = set(), [], None
    budgets = []
    for seed, s, c, p, reserve, ref, coarse in samples:
        if seed not in permitted:
            raise ValueError(f"Unregistered training seed {seed}")
        s, c = network._fields(s, c, redshift, box_len)
        if geometry is not None and geometry != c.shape:
            raise ValueError("Mixed training geometry")
        geometry = c.shape
        p, ref, coarse = (baseline._field(a, c.shape) for a in (p, ref, coarse))
        baseline._audit(s, c, p, reserve)
        u = local_bound(s, c, redshift, box_len)
        _, _, _, lo, hi, regressors = baseline._budget_terms(s, c, p, u)
        if hi > lo + 1.0e-12:
            leak = (np.average(ref, weights=c) - lo) / (hi - lo)
            budgets.append(
                (regressors[1:], logit(np.clip(leak, 1.0e-12, 1.0 - 1.0e-12)))
            )
        ids = _ids(len(c), seed)
        fine_mask = _periodic_labels(ref > 0.9)
        check_mask = _periodic_labels(coarse > 0.9)
        fs, cs = (np.bincount(a[a > 0], minlength=1) for a in (fine_mask, check_mask))
        _, _, stable, _ = _links(fine_mask, check_mask, fs, cs)
        # Weight stable islands at the object scale. The same near-boundary weight
        # reaches the immediate exterior so elongated islands cannot gain spurious bridges.
        boost = np.minimum(20.0, np.sqrt(96.0 / np.maximum(fs, 1))) * stable
        interior = boost[fine_mask] * (check_mask > 0)
        outer = maximum_filter(interior, size=3, mode="wrap")
        importance = (1.0 + 2.0 * interior + 0.8 * outer).ravel()[ids]
        features = np.column_stack([ch.ravel()[ids] for ch in _channels(p, s, c, u)])
        density, upper, target, check = (
            ch.ravel()[ids] for ch in (c / c.mean(), u, ref, coarse)
        )
        geom = _fft_setup(min(len(c), _PATCH), len(c) > _PATCH)
        patches = (density * target).reshape((-1, *geom[2].shape))
        spectrum = [_transform(patch, geom)[1] for patch in patches]
        groups.append(
            (features, upper, target, check, density, spectrum, geom, importance)
        )
        seen.add(int(seed))
    if not groups:
        raise ValueError("No training fields")
    mean = np.mean([g[0].mean(axis=0) for g in groups], axis=0)
    sd = np.sqrt(
        np.maximum(
            0.01, np.mean([np.mean((g[0] - mean) ** 2, axis=0) for g in groups], axis=0)
        )
    )
    prepared = []
    for x, u, ref, coarse, density, spec, geom, importance in groups:
        x = np.clip((x - mean) / sd, -7, 7)
        weights = density / density.sum()
        mass = np.dot(ref, weights)
        core = expit((ref - 0.9) / 0.04)
        core_weight = importance * (1.0 + 1.5 * core) * (1.0 - np.abs(coarse - ref))
        prepared.append(
            (x, u, ref, weights, mass, core, core_weight, density, spec, geom)
        )
    width = len(mean)
    rng = np.random.default_rng(7302)
    start = np.r_[
        rng.normal(0, 1.0 / np.sqrt(width), (width, _WIDTH)).ravel(),
        np.zeros(_WIDTH),
        rng.normal(0, 0.4, _WIDTH),
    ]

    def objective(theta: np.ndarray) -> tuple:
        w, b, v = _unpack(theta, width)
        total = 0.0
        dw, db, dv = np.zeros_like(w), np.zeros_like(b), np.zeros_like(v)
        for x, u, ref, weights, mass, core, cw, density, spec, geom in prepared:
            h = np.tanh(x @ w + b)
            y = _mass(h @ v, u, weights, mass)
            delta = y - ref
            soft = expit((y - 0.9) / 0.04)
            ds = soft - core
            loss = np.mean(delta * delta + 0.10 * cw * ds * ds)
            dy = (2.0 * delta + 5.0 * cw * ds * soft * (1 - soft)) / len(y)
            sl, sg = _spectral(y * density, spec, geom)
            total += loss + 0.045 * sl
            dy += 0.045 * sg * density
            slope = y * (1.0 - np.divide(y, u, out=np.zeros_like(y), where=u > 0))
            slope_sum = np.dot(slope, weights)
            if slope_sum > 0:
                dz = slope * (dy - weights * (np.dot(dy, slope) / slope_sum))
                dh = dz[:, None] * v * (1.0 - h * h)
                dw += x.T @ dh
                db += dh.sum(axis=0)
                dv += dz @ h
        reg = 5.0e-6
        return total / len(groups) + 0.5 * reg * np.dot(theta, theta), np.r_[
            dw.ravel(), db, dv
        ] / len(groups) + reg * theta

    solution = minimize(
        objective,
        start,
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 170, "ftol": 1e-11},
    )
    if not np.isfinite(solution.fun):
        raise ValueError("Non-finite patch decoder objective")
    if budgets:
        inputs, outputs = (
            np.asarray(a, dtype=float) for a in zip(*budgets, strict=True)
        )
        center, intercept = inputs.mean(axis=0), outputs.mean()
        inputs = inputs - center
        wmass = np.linalg.solve(
            inputs.T @ inputs + 0.05 * len(inputs) * np.eye(2),
            inputs.T @ (outputs - intercept),
        )
    else:
        center, intercept, wmass = np.zeros(2), logit(1.0e-12), np.zeros(2)
    return {
        "schema": _SCHEMA,
        "frozen_sha256": baseline.FROZEN_SHA256,
        "redshift": redshift,
        "box_len": box_len,
        "shape": list(geometry),
        "training_seeds": sorted(seen),
        "budget": [float(intercept), *center.tolist(), *wmass.tolist()],
        "mean": mean.tolist(),
        "sd": sd.tolist(),
        "theta": solution.x.tolist(),
        "training_loss": float(solution.fun),
    }


def predict(
    model: dict,
    source: np.ndarray,
    capacity: np.ndarray,
    frozen_field: np.ndarray,
    frozen_reserve: float,
    *,
    redshift: float = 6.5,
    box_len: float = 256.0,
) -> tuple[np.ndarray, dict]:
    """Forecast neutral fractions from native fields and the frozen angular-dose prior.

    Parameters
    ----------
    model : dict
        Patch model returned by fit.
    source, capacity : ndarray
        Escaped photons and hydrogen capacity on the original periodic grid.
    frozen_field, frozen_reserve : ndarray, float
        Native-only frozen forecast and unabsorbed photon count.
    redshift, box_len : float
        Coeval redshift and comoving box length in Mpc.

    Returns
    -------
    field, audit : ndarray, dict
        Predicted continuous neutral fraction and photon inventory.
    """
    s, c = network._fields(source, capacity, redshift, box_len)
    if (
        model["schema"] != _SCHEMA
        or model["shape"] != list(c.shape)
        or model["box_len"] != box_len
        or model["redshift"] != redshift
        or model["frozen_sha256"] != baseline.FROZEN_SHA256
    ):
        raise ValueError("Patch decoder geometry or provenance differs from training")
    p = baseline._field(frozen_field, c.shape)
    baseline._audit(s, c, p, frozen_reserve)
    upper = local_bound(s, c, redshift, box_len)
    atoms, photons, _, lo, hi, regressors = baseline._budget_terms(s, c, p, upper)
    bmass = np.asarray(model["budget"])
    target = float(
        lo
        + (hi - lo) * expit(bmass[0] + np.dot(regressors[1:] - bmass[1:3], bmass[3:]))
    )
    reserve = float(max(0.0, photons - atoms * (1.0 - target)))
    if target == lo and photons <= atoms:
        reserve = 0.0
    means, sd = np.asarray(model["mean"]), np.asarray(model["sd"])
    w, b, v = _unpack(np.asarray(model["theta"]), len(means))
    channels = [ch.astype(np.float32).ravel() for ch in _channels(p, s, c, upper)]
    z = np.empty(c.size)
    for start in range(0, c.size, _BLOCK):
        ids = slice(start, start + _BLOCK)
        x = np.clip((np.column_stack([ch[ids] for ch in channels]) - means) / sd, -7, 7)
        z[ids] = np.tanh(x @ w + b) @ v
    predicted = _mass(z, upper.ravel(), c.ravel() / float(atoms), target).reshape(
        c.shape
    )
    return predicted, baseline._audit(s, c, predicted, reserve)
