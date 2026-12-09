"""Continuous neutral-fraction emulator with directional source and shielding features."""

import os
from collections.abc import Iterable
from functools import lru_cache
from itertools import product

import numpy as np
from scipy.ndimage import (
    gaussian_filter,
    generate_binary_structure,
    maximum_filter,
    minimum_filter,
)
from scipy.optimize import minimize
from scipy.special import expit

from research.pc_analytic_emulator.exposure_features import _offsets
from research.pc_analytic_emulator.late_campaign.neural_runtime import encoder
from research.pc_analytic_emulator.late_campaign.neural_runtime.projection import (
    project,
)
from research.pc_analytic_emulator.late_candidate import local_bound
from research.pc_transfer_emulator import source_limited
from research.pc_transfer_emulator.dose_network import network

from . import island_emulator as baseline

SCHEMA = "angular-context-v1"
NAME = "angular_context"
CHUNK = 32768
WIDTH = 96


@lru_cache(maxsize=4)
def _paths(n: int) -> tuple:
    """Wrap 8L donor-centred prefixes into array-safe offsets on the single periodic grid."""
    starts, offsets, weights = _offsets(n * 8, 384)
    return starts, (offsets + n // 2) % n - n // 2, weights


def _fluence(s: np.ndarray, c: np.ndarray) -> tuple:
    """Estimate incident fluence from immutable source rates and latent opening times.

    In a fixed layer a source can illuminate a point for the part of the
    emission period after every intervening cell on that sightline has opened.
    Six 96-direction layers initialize these times. Sixteen 384-direction
    layers pool source rates over 8L and update the latent opening times.
    No checkpoint or directional photon reservoir is an input to the encoder.
    """
    _, _, _, initial, _ = encoder.exposure(s, c, depth=6)
    onset = np.array(initial, dtype=np.float64, order="C", copy=True)
    a = np.ascontiguousarray(c / c.mean())
    src = np.ascontiguousarray(s / c.mean())
    starts, offsets, weights = _paths(len(c))
    near, far = np.empty_like(a), np.empty_like(a)
    tail = np.zeros(1)
    threads = max(1, min(32, int(os.getenv("OMP_NUM_THREADS", "1").split(",")[0])))
    rc = encoder._kernel()(
        len(c),
        len(weights),
        16,
        threads,
        *[v.ctypes.data for v in (starts, offsets, weights, src, a, onset)],
        1.0,
        1.0,
        *[v.ctypes.data for v in (near, far, tail)],
    )
    if rc:
        raise RuntimeError("Native angular exposure pooling failed")
    return (near + far) / a, onset


def _context(s: np.ndarray, c: np.ndarray, p: np.ndarray, u: np.ndarray) -> list:
    """Pool periodic incident emission and cumulative neutral columns on 26 sightlines."""
    density = c / c.mean()
    src = s / c.mean()
    neutral = density * p
    columns = [p, u, np.log(density), np.log1p(s / c)]
    incoming, onset = _fluence(s, c)
    frac = np.clip(1.0 - s / c - incoming, 0.0, 1.0)
    columns.extend(
        (np.log1p(incoming), onset, frac, gaussian_filter(frac, 0.8, mode="wrap"))
    )
    faces = generate_binary_structure(3, 1)
    columns.extend(
        (
            maximum_filter(p, footprint=faces, mode="wrap") - p,
            p - minimum_filter(p, footprint=faces, mode="wrap"),
            np.sqrt(
                np.maximum(
                    gaussian_filter(p * p, 0.8, mode="wrap")
                    - gaussian_filter(p, 0.8, mode="wrap") ** 2,
                    0.0,
                )
            ),
        )
    )
    for scale in (0.65, 1.5, 3.0):
        columns.extend(
            [
                gaussian_filter(p, scale, mode="wrap"),
                np.log1p(gaussian_filter(src, scale, mode="wrap") / density),
            ]
        )
    # Each ray samples an oriented cone. Smooth the farther shells to cover
    # the cone footprint while resolving the sources in the nearest shell.
    distant = gaussian_filter(src, 0.9, mode="wrap")
    axes = (0, 1, 2)
    flux_sum, flux_sq, flux_max, shielding = (np.zeros_like(p) for _ in range(4))
    total = 0.0
    for direction in product((-1, 0, 1), repeat=3):
        length = float(np.linalg.norm(direction))
        if not length:
            continue
        # A shell contributes in proportion to dr along a fixed solid angle.
        # The inverse-cube weight compensates for the diagonal stencil spacing.
        weight = length**-3
        total += weight
        seen = np.zeros_like(p)
        column = np.zeros_like(p)
        for step in range(1, 5):
            offset = tuple(step * i for i in direction)
            emission = np.roll(src if step == 1 else distant, offset, axes)
            seen += (length * np.exp(-2.0 * column - 0.19 * step * length)) * emission
            column += length * np.roll(neutral, offset, axes)
        flux = np.log1p(seen / density)
        flux_sum += weight * flux
        flux_sq += weight * flux**2
        np.maximum(flux_max, flux, out=flux_max)
        shielding += weight * np.exp(-column)
    mean = flux_sum / total
    columns.extend(
        (
            mean,
            np.sqrt(np.maximum(flux_sq / total - mean**2, 0)),
            flux_max,
            shielding / total,
        )
    )
    return columns


def _design(x: np.ndarray, model: dict) -> np.ndarray:
    v = np.clip((x - model["center"]) / model["scale"], -5, 5)
    h = np.tanh(v @ model["hidden"] + model["bias"])
    return np.column_stack((np.ones(len(v)), v, h))


def _train_head(
    design: np.ndarray, target: np.ndarray, weights: np.ndarray, upper: np.ndarray
) -> list:
    # Continuous Bernoulli cross-entropy has its population optimum at the
    # conditional mean in [0,1]. A logistic link handles both endpoint phases.
    weights /= weights.sum()
    ridge = 1.0e-4

    def objective(beta: np.ndarray) -> tuple:
        logits = design @ beta
        loss = weights @ (np.logaddexp(0.0, logits) - target * logits)
        fraction = expit(logits)
        binary_score = (upper * fraction - 0.9) / 0.04
        label = expit((upper * target - 0.9) / 0.012)
        loss += 0.25 * (
            weights @ (np.logaddexp(0.0, binary_score) - label * binary_score)
        )
        grad = (
            0.25
            * (expit(binary_score) - label)
            * upper
            * fraction
            * (1 - fraction)
            / 0.04
        )
        diff = weights * (fraction - target + grad)
        return loss + 0.5 * ridge * (beta[1:] @ beta[1:]), design.T @ diff + np.r_[
            0.0, ridge * beta[1:]
        ]

    result = minimize(
        objective,
        np.zeros(design.shape[1]),
        method="L-BFGS-B",
        jac=True,
        options={"maxiter": 170, "ftol": 1.0e-10},
    )
    if not np.isfinite(result.fun) or not np.isfinite(result.x).all():
        raise FloatingPointError("Non-finite angular-context fit")
    return result.x.tolist()


def fit(
    samples: Iterable[tuple],
    *,
    redshift: float = 6.5,
    box_len: float = 256.0,
    training_seeds: Iterable[int] | None = None,
) -> dict:
    """Learn the bounded continuous neutral field and its photon reserve on training seeds."""
    allowed = set(
        training_seeds if training_seeds is not None else baseline.SPLITS["train"]
    )
    xs, ys, ws, upper = [], [], [], []
    budgets = []
    shape, seen = None, set()
    for seed, source, capacity, prior, reserve, fine, coarse in samples:
        if seed not in allowed:
            raise ValueError(f"{seed} is outside the training split")
        s, c = network._fields(source, capacity, redshift, box_len)
        if shape is not None and c.shape != shape:
            raise ValueError("Mixed training geometries")
        shape = c.shape
        p, fine, coarse = (baseline._field(x, shape) for x in (prior, fine, coarse))
        baseline._audit(s, c, p, reserve)
        seen.add(int(seed))
        u = local_bound(s, c, redshift, box_len)
        _, _, _q, floor, ceiling, inventory = baseline._budget_terms(s, c, p, u)
        room = ceiling - floor
        if room > 1.0e-12:
            fraction = np.clip(
                (np.average(fine, weights=c) - floor) / room, 1.0e-9, 1.0 - 1.0e-9
            )
            budgets.append((inventory, float(np.log(fraction / (1.0 - fraction)))))
        cols = _context(s, c, p, u)
        ids, weights = baseline._draw(np.random.default_rng(seed), p, fine, CHUNK)
        active = u.ravel()[ids] > 1.0e-6
        ids, weights = ids[active], weights[active]
        xs.append(np.column_stack([col.ravel()[ids] for col in cols]))
        y = np.clip(fine.ravel()[ids] / u.ravel()[ids], 0, 1)
        # Emphasize cells whose two angular labels agree on the continuous field.
        agreement = 1 - np.abs(fine.ravel()[ids] - coarse.ravel()[ids])
        ys.append(y)
        upper.append(u.ravel()[ids])
        boost = baseline._object_emphasis(p, fine, coarse).ravel()[ids]
        ws.append(weights * u.ravel()[ids] * (1 + agreement * (2 * y**4 + 3.0 * boost)))
    if not xs or not sum(len(x) for x in xs):
        raise ValueError("Expected training coevals with neutral support")
    x, y, w = map(np.concatenate, (xs, ys, ws))
    center = np.average(x, axis=0, weights=w)
    scale = np.maximum(np.sqrt(np.average((x - center) ** 2, axis=0, weights=w)), 0.05)
    rng = np.random.default_rng(80107)
    # Predict the fraction of the available neutral-mass interval occupied by
    # unabsorbed photons. Regressing the log odds resolves tiny late escape
    # fractions without subtracting the entire error in a nearly closed field.
    if budgets:
        inputs = np.array([row[0] for row in budgets])
        targets = np.array([row[1] for row in budgets])
        gram = inputs.T @ inputs + np.diag([0.0, 0.25, 0.25])
        budget = np.linalg.solve(gram, inputs.T @ targets).tolist()
    else:
        budget = [-32.0, 0.0, 0.0]
    model = {
        "schema": SCHEMA,
        "redshift": redshift,
        "box_len": box_len,
        "shape": list(shape),
        "baseline_sha256": baseline.FROZEN_SHA256,
        "training_seeds": sorted(seen),
        "center": center.tolist(),
        "scale": scale.tolist(),
        "hidden": (
            rng.normal(0, 1.4 / np.sqrt(x.shape[1]), (x.shape[1], WIDTH))
        ).tolist(),
        "bias": rng.uniform(-1.4, 1.4, WIDTH).tolist(),
        "budget": budget,
    }
    model["readout"] = _train_head(_design(x, model), y, w, np.concatenate(upper))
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
    """Apply the continuous angular-context head, then close the predicted photon inventory."""
    s, c = network._fields(source, capacity, redshift, box_len)
    p = baseline._field(frozen_field, c.shape)
    baseline._audit(s, c, p, frozen_reserve)
    if (
        model["schema"] != SCHEMA
        or model["baseline_sha256"] != baseline.FROZEN_SHA256
        or model["redshift"] != redshift
        or model["box_len"] != box_len
        or model["shape"] != list(c.shape)
    ):
        raise ValueError("Angular-context model and coeval configuration differ")
    direct = source_limited.predict(s, c, redshift, box_len=box_len)
    if direct is not None:
        field, reserve = direct
        return field, baseline._audit(s, c, field, reserve)
    u = local_bound(s, c, redshift, box_len)
    atoms, photons, _q, floor, ceiling, features = baseline._budget_terms(s, c, p, u)
    target = float(floor + (ceiling - floor) * expit(features @ model["budget"]))
    reserve = (
        0.0
        if target == floor and photons <= atoms
        else float(max(0.0, photons - atoms * (1.0 - target)))
    )
    cols = _context(s, c, p, u)
    raw = np.empty_like(c, order="C")
    for start in range(0, p.size, CHUNK):
        ids = slice(start, start + CHUNK)
        x = np.column_stack([col.ravel()[ids] for col in cols])
        raw.ravel()[ids] = u.ravel()[ids] * expit(_design(x, model) @ model["readout"])
    out = project(raw, c, target, u)
    return out, baseline._audit(s, c, out, reserve)
