"""Fit a bounded phase correction for the N=8 late neutral field.

Only training uses the target spectra. At each dose knot the predicted
hydrogen-weighted field supplies four periodic, real Fourier bands. Their
amplitudes and seven cellwise features perturb the neutral logits. A scalar
shift restores the incoming hydrogen budget. Cells at or above 0.8 are
held fixed so that no proposal can change sides of the strong-core cut.
The usual ordered decoder still projects and interpolates the proposals.
"""

from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.special import expit, logit

from research.pc_field_emulator.evaluation import _shell_geometry

from . import island_latent_trajectory as decoder
from .island_front_model import _capped_odds
from .island_learned_inventory import _fields

SCHEMA = "neutral-phase-response-v1"
_SHAPE = (11, 4)
_CUT = 0.8
_MIN_MASS = 1e-9
_MAX_MASS = 0.22
_RIDGE = 2e-5
_HUBER = 0.04


def _supported(c, redshift, box_len, periods):
    return c.shape == (8, 8, 8) and (redshift, box_len, periods) == (6.5, 16.0, 8)


@lru_cache(maxsize=1)
def _shell_masks():
    eligible, labels, _, shells, _ = _shell_geometry(8, 16.0)
    masks = np.zeros((len(shells), *eligible.shape), dtype=bool)
    masks[:, eligible] = labels[None, :] == shells[:, None]
    return masks


def _bands(field):
    """Return each real shell projection and its squared norm, omitting DC."""
    ft = np.fft.rfftn(field, axes=(0, 1, 2))
    modes = np.fft.irfftn(_shell_masks() * ft, s=field.shape, axes=(1, 2, 3))
    flat = modes.reshape(len(modes), -1)
    return flat, np.sum(flat**2, axis=1)


@dataclass(frozen=True)
class _Context:
    density: np.ndarray
    fixed: np.ndarray
    span: np.ndarray
    logits: np.ndarray
    factors: np.ndarray
    features: np.ndarray
    target: float


def _context(s, c, x, upper, mass):
    # Keep the clipped upper logit finite even for float32 input checkpoints.
    s, c, x, upper = (np.asarray(v, dtype=float) for v in (s, c, x, upper))
    density = c / c.mean()
    fixed = np.where(x >= _CUT, x, 0.0)
    span = np.where(x >= _CUT, 0.0, np.minimum(upper, _CUT))
    target = mass - np.average(fixed, weights=density)
    if target <= 0 or target >= np.average(span, weights=density):
        return None
    q = np.divide(x, span, out=np.zeros_like(x), where=span > 0)
    logits = logit(np.clip(q, 1e-14, 1 - 1e-14))
    # The derivative of the common log-odds shift removes the mean in
    # this measure. Normalize each band in that same measure.
    w = (density * span * expit(logits) * expit(-logits)).ravel()
    w /= w.sum()
    bands, _ = _bands(x * density)
    bands -= bands @ w[:, None]
    bands /= np.maximum(np.sqrt((bands**2) @ w[:, None]), 1e-14)
    sharp = (logits.ravel() - logits.ravel() @ w).clip(-4.0, 4.0)
    local = np.stack(
        [
            sharp,
            np.log(density.ravel()),
            0.3 * np.log(s.ravel() / s.mean() + 1e-6),
            x.ravel(),
            upper.ravel(),
            x.ravel() ** 2,
            np.tanh(sharp),
        ]
    )
    features = np.vstack((local, bands))
    features -= features @ w[:, None]
    a, b, d = 1.0 / (1.0 + (mass / np.array([0.06, 0.01, 0.002])) ** 2)
    factors = np.array([1.0 - a, a - b, b - d, d])
    return _Context(density, fixed, span, logits, factors, features, target)


def _update(ctx, weights):
    # Bound the learned shift smoothly, before the exact inventory projection.
    shift = np.tanh((weights @ ctx.factors) @ ctx.features / 2.0)
    logits = ctx.logits + 2.0 * shift.reshape(ctx.logits.shape)
    free = _capped_odds(logits, ctx.span, ctx.density, ctx.target)
    return ctx.fixed + free, shift


def apply(head, s, c, raw, upper, mass, *, redshift, box_len, periods=8):
    """Correct a proposal before dose ordering, leaving unsupported runs untouched."""
    if head.get("schema") != SCHEMA:
        raise ValueError("Unknown neutral phase correction")
    if not (
        _supported(c, redshift, box_len, periods)
        and _MIN_MASS < mass < _MAX_MASS
        and np.any(s)
    ):
        return raw
    weights = np.asarray(head["weights"], dtype=float)
    if weights.shape != _SHAPE or not np.all(np.isfinite(weights)):
        raise ValueError("Invalid neutral phase weights")
    ctx = _context(s, c, raw, upper, mass)
    if ctx is None:
        return raw
    if head.get("tail_only"):
        if mass >= 0.01:
            return raw
        t = (mass / 0.01) ** 2
        gain = (1 - t) ** 2 * (1 + 2 * t)
        return raw + gain * (_update(ctx, weights)[0] - raw)
    return _update(ctx, weights)[0]


def _equations(ctx, truth, target_power, mass, weights):
    """Build one Gauss-Newton system including the derivative of mass projection."""
    x, shift = _update(ctx, weights)
    free = x - ctx.fixed
    tangent = free * np.divide(
        ctx.span - free,
        ctx.span,
        out=np.zeros_like(x),
        where=ctx.span > 0,
    )
    derivative = ctx.features * (1 - shift**2)
    measure = (ctx.density * tangent).ravel()
    derivative -= derivative @ (measure[:, None] / max(measure.sum(), 1e-30))
    dx = derivative * tangent.ravel()

    # Parseval gives d log P_j / d B = 2 B_j / ||B_j||² for B = density * x.
    # Mean B is fixed by construction. Match normalized power in all shells.
    bands, power = _bands(ctx.density * x)
    power = np.maximum(power, 1e-30)
    jac = (2 * bands / power[:, None] * ctx.density.ravel()) @ dx.T
    residual = np.log(target_power / power)
    sigma = _HUBER * (1 + 0.5 / (0.1 + 80 * mass))
    w = np.array([2.0, 1.0, 1.0, 1.0]) * (_HUBER / sigma) ** 2 / len(power)
    w /= np.maximum(1.0, np.abs(residual) / sigma)
    error = (truth - x).ravel()
    h = 0.8 / x.size / (0.05 + mass) / np.maximum(1.0, np.abs(error) / _HUBER)
    lhs = (jac.T * w) @ jac + (dx * h) @ dx.T
    rhs = jac.T @ (w * residual) + dx @ (h * error)
    return np.kron(lhs, np.outer(ctx.factors, ctx.factors)), np.outer(
        rhs, ctx.factors
    ).ravel()


def _allowed(row, allowed):
    if int(row["seed"]) not in allowed:
        raise ValueError("Phase correction sample outside training_seeds")
    return (
        row.get("directions", 1536) == 1536
        and row.get("doses", 32) == 32
        and _supported(row["c"], row["redshift"], row["box_len"], row["periods"])
    )


def _example(row):
    s, c = _fields(row["s"], row["c"])
    x, y = (np.asarray(row[k], dtype=float) for k in ("x", "y"))
    upper = decoder.local_bound(s, c, row["redshift"], row["box_len"])
    for field in (x, y):
        if (
            field.shape != c.shape
            or not np.isfinite(field).all()
            or field.min() < 0
            or np.any(field > upper + 1e-11)
        ):
            raise ValueError("Invalid neutral field for phase correction")
    m, mt = np.average(x, weights=c), np.average(y, weights=c)
    if not (np.any(s) and _MIN_MASS < m < _MAX_MASS and mt > _MIN_MASS):
        return None
    ctx = _context(s, c, x, upper, m)
    if ctx is None:
        return None
    _, power = _bands(ctx.density * y)
    if np.any(power <= 1e-30) or np.any(_bands(ctx.density * x)[1] <= 1e-30):
        return None
    return ctx, y, power * (m / mt) ** 2, m


def fit(rows, *, training_seeds, control_sha256):
    """Fit from ordered control predictions x and paired full-dose targets y."""
    allowed = set(map(int, training_seeds))
    samples, seeds = [], set()
    for row in rows:
        if _allowed(row, allowed):
            # Keep even a discarded IC in provenance if its reference was inspected.
            seeds.add(int(row["seed"]))
            sample = _example(row)
            if sample is not None:
                samples.append(sample)
    if not samples:
        raise ValueError("No resolved phase calibration examples")
    weights = np.zeros(_SHAPE)
    ridge = _RIDGE * len(samples)
    for _ in range(3):
        lhs = ridge * np.eye(weights.size)
        rhs = -ridge * weights.ravel()
        for sample in samples:
            a, b = _equations(*sample, weights)
            lhs += a
            rhs += b
        weights += 0.85 * np.linalg.solve(lhs, rhs).reshape(_SHAPE)
    return {
        "schema": SCHEMA,
        "weights": weights.tolist(),
        "records": len(samples),
        "training_seeds": sorted(seeds),
        "control_sha256": control_sha256,
    }


def fit_control(control, rows, *, training_seeds):
    """Fit from authenticated training trajectories and a frozen ordered decoder.

    Fit the inventory and any spatial corrections first. The caller must
    attach the returned head to this exact control and carry the training
    seeds into the descendant checkpoint.
    """
    decoder._verify(control)
    if (
        control.get("decoder") != "ordered-dose-v1"
        or not control.get("continuous")
        or not control.get("geometry")
        or "competition_spectra" in control["geometry"]
    ):
        raise ValueError("Expected an ordered control without a phase correction")
    allowed = set(map(int, training_seeds))
    if allowed.intersection(control.get("spectral_training_seeds", ())):
        raise ValueError("Phase training overlaps reserved spectral calibration")

    def examples():
        for row in rows:
            if not _allowed(row, allowed):
                continue
            if row.get("directions") != 1536 or row["stages"][-1] != 32:
                raise ValueError("Expected full-dose q1536 training targets")
            geom = {k: row[k] for k in ("redshift", "box_len", "periods")}
            x, _ = decoder.predict(control, row["s"], row["c"], **geom)
            yield {**row, "x": x, "y": row["xhi_stages"][-1]}

    return fit(examples(), training_seeds=allowed, control_sha256=control["sha256"])
