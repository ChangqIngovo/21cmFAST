"""Fit a bounded neutral-fraction readout and reconcile its odds with the photon inventory."""

from collections.abc import Iterable
from itertools import product

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.optimize import brentq, least_squares, minimize
from scipy.special import expit, logit

from research.pc_analytic_emulator.late_candidate import local_bound
from research.pc_field_emulator.evaluation import _shell_geometry
from research.pc_transfer_emulator.dose_network import network

from . import island_emulator as baseline
from .pretraining_audit import SPLITS

_SCHEMA = "bounded-neutral-front-v1"
VARIANT = "bounded_front"
_LIMIT = 24576
_CHUNK = 65536


def _columns(p: np.ndarray, s: np.ndarray, c: np.ndarray, u: np.ndarray) -> tuple:
    log_density = np.tanh(np.log(c / c.mean()))
    source_ratio = np.tanh(np.log1p(s / c))
    donor = np.maximum(s - c, 0.0)
    fraction = np.divide(p, u, out=np.zeros_like(p), where=u > 0)
    prior = logit(np.clip(fraction, 0.005, 0.995))
    cols = [2 * p - 1, 2 * u - 1, log_density, source_ratio, prior / 5.3]
    for width in (1.0, 2.0, 4.0):
        environment = gaussian_filter(p, width, mode="wrap")
        second = gaussian_filter(p * p, width, mode="wrap")
        local_atoms = gaussian_filter(c, width, mode="wrap")
        near = gaussian_filter(donor, width, mode="wrap") / local_atoms
        cols.extend(
            (
                2 * environment - 1,
                2 * np.sqrt(np.maximum(0.0, second - environment**2)),
                np.tanh(np.log1p(near)),
                np.tanh(np.log(c / local_atoms)),
            )
        )
    # Nearby sources at the same radius may illuminate the grid from a single
    # direction or surround it. Accumulate three near-neighbour shells along
    # the 26 lattice directions, attenuating the signal by intervening neutral
    # columns of the frozen field. Only these summary features enter inference.
    density = c / c.mean()
    neutral = np.minimum(p * density, 8.0)
    source_strength = donor / c.mean()
    angular_sum = np.zeros_like(c)
    angular_max = np.zeros_like(c)
    open_sum = np.zeros_like(c)
    immediate = np.zeros_like(c)
    for direction in product((-1, 0, 1), repeat=3):
        norm2 = sum(component**2 for component in direction)
        if norm2 == 0:
            continue
        column = np.zeros_like(c)
        flux = np.zeros_like(c)
        unshielded = np.zeros_like(c)
        for step in (1, 2, 3):
            shift = tuple(step * component for component in direction)
            entering = np.roll(source_strength, shift, axis=(0, 1, 2)) / (
                step**2 * norm2
            )
            if step == 1:
                immediate += entering
            unshielded += entering
            flux += entering * np.exp(-column * np.sqrt(norm2))
            if step != 3:
                column += np.roll(neutral, shift, axis=(0, 1, 2))
        angular_sum += flux
        np.maximum(angular_max, flux, out=angular_max)
        open_sum += unshielded
    cols.extend(
        (
            np.tanh(np.log1p(immediate / 8.0)),
            np.tanh(np.log1p(angular_sum / 8.0)),
            np.tanh(np.log1p(angular_max)),
            angular_max / np.maximum(1e-8, angular_sum),
            angular_sum / np.maximum(1e-8, open_sum),
        )
    )
    return tuple(col.ravel() for col in cols)


def _capped_odds(
    logits: np.ndarray, upper: np.ndarray, capacity: np.ndarray, target: float
) -> np.ndarray:
    """Match the requested mass by a common log-odds shift within local bounds."""
    weights = capacity * upper
    available = float(np.sum(weights))
    desired = float(np.sum(capacity) * target)
    if desired <= 0 or available == 0:
        return np.zeros_like(upper)
    if desired >= available:
        return upper.copy()

    # Near full capacity, subtracting two sums of order available can
    # erase the sign at either end of the bracket. Solve the same equation
    # for the unfilled mass, using 1 - expit(t) = expit(-t).
    deficit = available - desired
    near_cap = deficit <= np.sqrt(np.finfo(float).eps) * available

    def residual(shift: float) -> float:
        if near_cap:
            return float(deficit - np.sum(weights * expit(-(logits + shift))))
        return float(np.sum(weights * expit(logits + shift)) - desired)

    uniform = np.log(desired) - np.log(deficit)
    low = uniform - float(logits.max()) - 1
    high = uniform - float(logits.min()) + 1
    shift = brentq(residual, low, high, xtol=1e-14, rtol=1e-15)
    if near_cap:
        return upper - upper * expit(-(logits + shift))
    return upper * expit(logits + shift)


def _logits(
    model: dict, s: np.ndarray, c: np.ndarray, p: np.ndarray, u: np.ndarray
) -> np.ndarray:
    cols = _columns(p, s, c, u)
    hidden, bias, coef = (np.asarray(model[key]) for key in ("hidden", "bias", "coef"))
    logits = np.empty(c.shape)
    for first in range(0, c.size, _CHUNK):
        region = slice(first, first + _CHUNK)
        logits.ravel()[region] = baseline._design(cols, region, hidden, bias) @ coef
    return logits


def _front_basis(
    z: np.ndarray, u: np.ndarray, c: np.ndarray, target: float
) -> np.ndarray:
    field = _capped_odds(z, u, c, target)
    brightness = field * c / c.mean()
    near = gaussian_filter(brightness, 1.0, mode="wrap")
    far = gaussian_filter(brightness, 3.0, mode="wrap")
    front = field - gaussian_filter(field, 1.0, mode="wrap")
    return np.stack((z, far, near - far, brightness - near, front), axis=-1)


def _fit_spectrum(model: dict, fields: list, box_len: float) -> list:
    first = np.array([1.0, 0.0, 0.0, 0.0, 0.0])
    n = model["shape"][0]
    modes, shells, mirror, occupied, _ = _shell_geometry(n, box_len)
    primary = occupied[occupied + 0.5 <= n / 4]

    def powers(field: np.ndarray, c: np.ndarray) -> np.ndarray:
        transform = np.fft.rfftn(field * c)[modes]
        return np.bincount(shells, weights=mirror * abs(transform) ** 2)[primary]

    cases = []
    for s, c, p, u, ref, floor, ceiling, feature in fields:
        target = float(floor + (ceiling - floor) * expit(feature @ model["mass"]))
        reference = powers(ref, c)
        active = reference > np.sum(ref * c) ** 2 * (64 * np.finfo(float).eps) ** 2
        if not np.any(active):
            continue
        basis = _front_basis(_logits(model, s, c, p, u), u, c, target)
        cases.append((basis, c, u, target, ref, active, reference[active]))
    if not cases:
        return first.tolist()

    def objective(coefficients: np.ndarray) -> np.ndarray:
        residual = []
        for basis, c, u, target, ref, active, reference in cases:
            x = _capped_odds(basis @ coefficients, u, c, target)
            ratio = np.maximum(powers(x, c)[active] / reference, 1e-12)
            residual.extend(np.log(ratio) * np.sqrt(3 / len(ratio)))
            neutral_bias = np.mean(expit(50 * (x - 0.9)) - expit(50 * (ref - 0.9)))
            residual.extend(
                (
                    0.5 * np.mean(x**2 - ref**2),
                    neutral_bias / max(0.05, np.mean(ref > 0.9)),
                    6.0 * np.mean(abs(x - ref)),
                )
            )
        residual.extend(0.02 * (coefficients - first))
        return np.asarray(residual)

    fitted = least_squares(
        objective, first, bounds=([0.5, -4, -4, -4, -4], [2, 4, 4, 4, 4]), max_nfev=24
    )
    return fitted.x.tolist()


def fit(
    samples: Iterable[tuple],
    *,
    redshift: float = 6.5,
    box_len: float = 256.0,
    training_seeds: Iterable[int] | None = None,
) -> dict:
    """Fit a soft neutral-fraction likelihood and a separate mass constraint.

    Parameters
    ----------
    samples : iterable
        Seed, source, capacity, frozen xHI, frozen reserve and two teacher fields.
        The higher-direction field is the continuous target.
    redshift, box_len : float
        Training epoch and comoving periodic side length in Mpc.
    training_seeds : iterable of int, optional
        Allowed training realizations. Defaults to the registered Gadi training set.

    Returns
    -------
    dict
        Fitted coefficients and training provenance, serializable as JSON.
    """
    allowed = set(SPLITS["train"] if training_seeds is None else training_seeds)
    seen = set()
    rng = np.random.default_rng(20261209)
    hidden = rng.normal(0.0, 0.7, size=(22, 64))
    bias = rng.normal(0.0, 0.8, size=hidden.shape[1])
    terms, targets, weights = [], [], []
    calibration = []
    mass_terms, mass_targets = [], []
    shape = None
    for seed, source, capacity, frozen, reserve, fine, coarse in samples:
        if seed not in allowed:
            raise ValueError(f"Seed {seed} is outside the training set")
        s, c = network._fields(source, capacity, redshift, box_len)
        if shape is not None and shape != c.shape:
            raise ValueError("Training grid geometries differ")
        shape = c.shape
        p, ref, check = (baseline._field(x, shape) for x in (frozen, fine, coarse))
        baseline._audit(s, c, p, reserve)
        u = local_bound(s, c, redshift, box_len)
        _, _, _, floor, ceiling, feature = baseline._budget_terms(s, c, p, u)
        calibration.append((s, c, p, u, ref, floor, ceiling, feature))
        room = float(ceiling - floor)
        if room > 1e-12:
            fraction = (np.average(ref, weights=c) - floor) / room
            mass_targets.append(float(logit(np.clip(fraction, 1e-8, 1 - 1e-8))))
            mass_terms.append(feature)
        ids, sample_w = baseline._draw(np.random.default_rng(int(seed)), p, ref, _LIMIT)
        cols = _columns(p, s, c, u)
        design = baseline._design(cols, ids, hidden, bias)
        bound = u.ravel()[ids]
        y = np.divide(
            ref.ravel()[ids], bound, out=np.zeros_like(bound), where=bound > 0
        )
        agreement = 1 - np.abs(ref.ravel()[ids] - check.ravel()[ids])
        objects = baseline._object_emphasis(p, ref, check).ravel()[ids]
        importance = 1 + agreement * (2 * ref.ravel()[ids] + objects)
        weight = sample_w * importance * bound**2
        if weight.sum() > 0:
            terms.append(design)
            targets.append(np.clip(y, 0, 1))
            weights.append(weight / weight.sum())
        seen.add(int(seed))
    if shape is None:
        raise ValueError("No training examples")
    width = len(hidden) + len(bias) + 1
    coef = np.zeros(width)
    if terms:
        x, y, w = (
            np.concatenate(terms),
            np.concatenate(targets),
            np.concatenate(weights),
        )
        w /= w.sum()
        ridge = 3e-5

        def loss(beta: np.ndarray) -> tuple:
            z = x @ beta
            penalty = 0.5 * ridge * (beta[1:] @ beta[1:])
            grad = x.T @ (w * (expit(z) - y))
            grad[1:] += ridge * beta[1:]
            return float(w @ (np.logaddexp(0.0, z) - y * z) + penalty), grad

        result = minimize(
            loss,
            coef,
            method="L-BFGS-B",
            jac=True,
            options={"maxiter": 400, "ftol": 1e-11},
        )
        if not np.all(np.isfinite(result.x)) or not np.isfinite(result.fun):
            raise ValueError("Invalid fitted front coefficients")
        coef = result.x
    if mass_terms:
        mx, my = np.array(mass_terms), np.array(mass_targets)
        ridge = np.diag([1e-12, 0.1, 0.1])
        mass = np.linalg.solve(mx.T @ mx + ridge, mx.T @ my)
    else:
        mass = np.zeros(3)
    model = {
        "schema": _SCHEMA,
        "variant": VARIANT,
        "training_seeds": sorted(seen),
        "shape": list(shape),
        "redshift": redshift,
        "box_len": box_len,
        "baseline_sha256": baseline.FROZEN_SHA256,
        "hidden": hidden.tolist(),
        "bias": bias.tolist(),
        "coef": coef.tolist(),
        "mass": mass.tolist(),
    }
    model["front"] = _fit_spectrum(model, calibration, box_len)
    return model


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
    """Predict bounded xHI from native fields and the frozen network.

    Parameters
    ----------
    model : dict
        Trained bounded-front bundle.
    source, capacity, frozen_field : ndarray
        Co-registered source photons, atoms and frozen neutral fraction.
    frozen_reserve : float
        Independently predicted reserve of the frozen network.
    redshift, box_len : float
        Redshift and comoving side length of the native input.

    Returns
    -------
    tuple
        Continuous neutral fraction and emitted, absorbed and unabsorbed counts.
    """
    s, c = network._fields(source, capacity, redshift, box_len)
    if (
        model["schema"] != _SCHEMA
        or model["baseline_sha256"] != baseline.FROZEN_SHA256
        or model["redshift"] != redshift
        or model["box_len"] != box_len
        or model["shape"] != list(c.shape)
    ):
        raise ValueError("Bounded-front geometry or provenance mismatch")
    p = baseline._field(frozen_field, c.shape)
    baseline._audit(s, c, p, frozen_reserve)
    u = local_bound(s, c, redshift, box_len)
    atoms, photons, _, floor, ceiling, feature = baseline._budget_terms(s, c, p, u)
    target = float(floor + (ceiling - floor) * expit(feature @ model["mass"]))
    z = _logits(model, s, c, p, u)
    basis = _front_basis(z, u, c, target)
    field = _capped_odds(basis @ model["front"], u, c, target)
    reserve = float(max(0.0, photons - atoms * (1.0 - target)))
    return field, baseline._audit(s, c, field, reserve)
