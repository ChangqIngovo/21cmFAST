"""Distil the evolving neutral field into a recurrent, mass-constrained neural emulator."""

import argparse
import inspect
import json
from collections.abc import Callable, Iterable, Iterator, Sequence
from itertools import product
from pathlib import Path
from tempfile import NamedTemporaryFile

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import expit, logit

from research.pc_analytic_emulator.late_candidate import local_bound
from research.pc_field_emulator.evaluation import _shell_geometry

from . import island_distilled_emulator as base
from .island_front_model import _capped_odds

SCHEMA = "learned-native-neutral-trajectory-v1"
STAGES = (8, 16, 24, 32)
_AXES = (0, 1, 2)


def _stage_inputs(
    parent: dict,
    s: np.ndarray,
    c: np.ndarray,
    z: float,
    box: float,
    periods: int,
    stages: Sequence[int],
) -> Iterator[tuple]:
    for k in stages:
        source = s * (k / 32)
        raw, audit = base.predict(
            parent, source, c, redshift=z, box_len=box, periods=periods
        )
        yield k, raw, audit, local_bound(source, c, z, box)


def _shell(a: np.ndarray, width: int = 1) -> tuple[np.ndarray, ...]:
    mean, lo, hi = np.zeros_like(a), np.full_like(a, np.inf), np.full_like(a, -np.inf)
    for axis in _AXES:
        for sign in (-1, 1):
            n = np.roll(a, sign * width, axis)
            mean += n / 6
            np.minimum(lo, n, out=lo)
            np.maximum(hi, n, out=hi)
    return mean, lo, hi


def _angle(field: np.ndarray, upper: np.ndarray) -> np.ndarray:
    return np.arcsin(
        np.sqrt(
            np.clip(
                np.divide(field, upper, out=np.zeros_like(upper), where=upper > 1e-14),
                0,
                1,
            )
        )
    )


def _features(
    s: np.ndarray,
    c: np.ndarray,
    prev: np.ndarray,
    old_base: np.ndarray,
    raw: np.ndarray,
    upper: np.ndarray,
    dose: int,
    z: float,
    box: float,
    periods: int,
    *,
    directional: bool = False,
    continuous: bool = False,
) -> np.ndarray:
    dtype = np.float32
    c = (c / c.mean()).astype(dtype)
    e = float(s.mean())
    light = np.asarray(s * (dose / 32), dtype=dtype)
    old, raw, history = (np.asarray(a, dtype=dtype) for a in (prev, raw, old_base))
    delta = (history - raw).clip(-1, 1)
    err = old - history

    # Preserve distance from the decision surface in all six mask channels.
    def confidence(a):
        return expit((a - 0.9) / 0.035) if continuous else (a > 0.9).astype(dtype)

    old_core = confidence(old)
    opaque = old * c
    ionized = (1 - old) * c
    active_source = np.maximum(0.0, light - c * (1 - upper))
    # Copy each column directly to the inference matrix. Accumulating all full
    # cubes before stacking would hold several extra gigabytes at N=128.
    features = np.empty((c.size, 118 if directional else 91), dtype=dtype)
    index = 0

    def extend(arrays: Iterable[np.ndarray]) -> None:
        nonlocal index
        for array in arrays:
            features[:, index] = array.reshape(-1)
            index += 1

    extend(
        (
            raw,
            old,
            history,
            upper,
            _angle(raw, upper),
            delta,
            err,
            np.log(c),
            np.log1p(light),
            np.sqrt(light / (0.1 + light)),
            np.log1p(active_source),
            old_core,
            confidence(raw),
        )
    )
    for v in (
        dose / 32,
        e,
        dose / 32 * e,
        np.log1p(z),
        np.log(box / len(c)),
        np.log(periods / 8),
    ):
        features[:, index] = np.float32(v)
        index += 1
    for n in (1, 2):
        for a in (raw, old, delta, err):
            avg, lo, hi = _shell(a, n)
            extend((avg - a, hi - lo, hi - a))
    for width in (0.65, 1.3, 2.6, 5.2):

        def smooth(a: np.ndarray, sigma: float = width) -> np.ndarray:
            return gaussian_filter(a, sigma, mode="wrap")

        available = smooth(opaque)
        local = smooth(c)
        moving = smooth(c * delta)
        brighter = smooth(active_source)
        # Incoming illumination and available surface are sampled on the same
        # neighbourhood. This gives closed and open surroundings distinct features.
        supply = np.log1p(brighter / (0.04 + available))
        arrival = smooth(active_source / (0.04 + available)) * (0.05 + old)
        shadow = smooth(active_source * smooth(ionized) / (0.06 + available)) / local
        extend(
            (
                available / local,
                moving / local,
                smooth(c * raw) / local,
                smooth(c * err) / local,
                np.log1p(brighter),
                supply,
                np.log1p(arrival),
                np.log1p(shadow),
                smooth(old_core),
            )
        )
        energy_grad, atom_grad, alignment = (np.zeros_like(old) for _ in range(3))
        for axis in _AXES:
            gl = np.roll(supply, 1, axis) - np.roll(supply, -1, axis)
            gn = np.roll(available, 1, axis) - np.roll(available, -1, axis)
            energy_grad += gl * gl
            atom_grad += gn * gn
            alignment += gl * gn
        extend(
            (
                np.log1p(width**2 * energy_grad),
                np.log1p(width**2 * atom_grad),
                np.arcsinh(width**2 * alignment),
            )
        )
    if directional:
        # Directional receptive fields compare exposed and shielded boundaries at
        # successive neural stages. These are bounded lattice convolutions.
        light_field = np.log1p(active_source)
        radiance = gaussian_filter(light_field, 0.65, mode="wrap")
        for ring in (1, 2, 3):
            streams = [np.zeros_like(old) for _ in range(8)]
            maximum = np.zeros_like(old)
            count = 0
            for d in product((-1, 0, 1), repeat=3):
                if sum(v * v for v in d) != ring:
                    continue
                count += 1

                def shift(
                    image: np.ndarray, r: int, direction: tuple[int, ...] = d
                ) -> np.ndarray:
                    return np.roll(image, tuple(r * j for j in direction), axis=_AXES)

                near = shift(opaque, 1)
                centre = shift(opaque, 2)
                exposed = np.exp(-2.0 * near - 0.8 * centre)
                direct = shift(light_field, 1)
                middle = shift(radiance, 2)
                far = shift(radiance, 4)
                p1 = shift(raw, 1)
                d1 = shift(delta, 1)
                opposing = shift(opaque, -1)
                open_side = middle * np.exp(-2.0 * near) + 0.5 * far * exposed
                for view, signal in zip(
                    streams,
                    (
                        direct,
                        middle * near,
                        open_side,
                        open_side * direct,
                        open_side * opposing,
                        d1 * opposing,
                        near * p1,
                        exposed * shift(err, 2),
                    ),
                    strict=True,
                ):
                    view += signal
                np.maximum(maximum, open_side, out=maximum)
            extend(v / count for v in streams)
            extend((maximum,))
    assert index == features.shape[1]
    return features


def _project(
    trial: np.ndarray, upper: np.ndarray, capacity: np.ndarray, mass: float
) -> np.ndarray:
    ratio = np.divide(trial, upper, out=np.zeros_like(upper), where=upper > 0)
    return _capped_odds(logit(np.clip(ratio, 1e-9, 1 - 1e-9)), upper, capacity, mass)


def _prediction(head: dict, columns: np.ndarray) -> np.ndarray:
    result = np.empty(len(columns), np.float64)
    mean, sd = (np.asarray(head[k], np.float32) for k in ("mean", "scale"))
    weights = [np.asarray(w, np.float32) for w in head["weights"]]
    bias = [np.asarray(w, np.float32) for w in head["bias"]]
    for start in range(0, len(columns), 32768):
        h = np.clip((columns[start : start + 32768] - mean) / sd, -8, 8)
        for w, b in zip(weights[:-1], bias[:-1], strict=True):
            h = np.maximum(h @ w + b, 0.0)
        result[start : start + len(h)] = (h @ weights[-1] + bias[-1]).ravel()
    return result.reshape(-1)


def _update(
    head: dict,
    x: np.ndarray,
    raw: np.ndarray,
    upper: np.ndarray,
    prior: np.ndarray,
    c: np.ndarray,
    mass: float,
    *,
    continuous: bool = False,
) -> np.ndarray:
    # Locally emitted photons always absorb first. Earlier neutral budgets are
    # a second upper bound when compatible with the assigned total neutral mass.
    cap = np.minimum(upper, prior)
    shortfall = mass - np.average(cap, weights=c)
    if continuous and shortfall > 0:
        spare = upper - cap
        gap = np.average(spare, weights=c)
        if gap > 0:
            cap = cap + min(1.0, shortfall / gap) * spare
    elif shortfall > 1e-13:
        cap = upper
    if mass <= 0 or mass >= 1:
        return np.full_like(c, mass)
    angle = _angle(raw, upper)
    shift = _prediction(head, x).reshape(c.shape) / head["target_scale"]
    shift *= head.get("gain", 1.0)
    trial = upper * np.square(np.sin(np.clip(angle + shift, 0, np.pi / 2)))
    return _project(np.minimum(trial, cap), cap, c, mass)


def _spectral_context(
    field: np.ndarray, s: np.ndarray, c: np.ndarray, z: float, box: float, periods: int
) -> tuple[np.ndarray, ...]:
    u = local_bound(s, c, z, box)
    density = c / c.mean()
    b = field * density
    # Four spatial bands of the density-weighted neutral field enter the learned gain.
    low = [b] + [gaussian_filter(b, sig, mode="wrap") for sig in (0.65, 1.4, 3.1)]
    sd = max(0.06, float(b.std()))
    features = [
        np.clip(a / sd, -6, 6)
        for a in (
            low[0] - low[1],
            low[1] - low[2],
            low[2] - low[3],
            low[3] - low[3].mean(),
        )
    ]
    frac = np.divide(field, u, out=np.zeros_like(c), where=u > 1e-12)
    logits = logit(np.clip(frac, 1e-8, 1 - 1e-8))
    features.extend(
        [
            np.clip(logits / 3, -2, 2),
            4 * (field - 0.5),
            np.log(density),
            np.exp(-(((field - 0.9) / 0.08) ** 2)),
        ]
    )
    low = np.where(field > 0.9, 0.9, 0.0)
    hi = np.where(field > 0.9, u, np.minimum(0.9, u))
    span = np.maximum(hi - low, 0)
    ratio = np.divide(field - low, span, out=np.zeros_like(field), where=span > 0)
    return (
        np.stack(features, axis=-1),
        logit(np.clip(ratio, 1e-12, 1 - 1e-12)),
        span,
        low,
    )


def _spectral_factors(
    s: np.ndarray, c: np.ndarray, z: float, box: float, periods: int
) -> np.ndarray:
    e = float(s.mean() / c.mean())
    return np.array([1.0, np.clip((e - 0.87) / 0.13, -1.25, 1.25), float(len(c) == 8)])


def _spectral_fit(
    records: Iterable[tuple], reg: float = 0.002, *, joint: bool = False
) -> np.ndarray:
    xx = []
    yy = []
    ww = []
    for field, y, s, c, z, box, p in records:
        if np.average(y, weights=c) < 0.007 or np.average(field, weights=c) < 0.007:
            continue
        f, logits, u, _ = _spectral_context(field, s, c, z, box, p)
        a = expit(logits)
        d = u * a * (1 - a)
        f -= (c[..., None] * d[..., None] * f).sum(axis=(0, 1, 2)) / max(
            np.sum(c * d), 1e-10
        )
        dx = d[..., None] * f
        eligible, labels, mirror, occupied, _ = _shell_geometry(len(c), box)

        def co(
            x: np.ndarray,
            capacity: np.ndarray = c,
            modes: np.ndarray = eligible,
            shell: np.ndarray = labels,
            multiplicity: np.ndarray = mirror,
            nonempty: np.ndarray = occupied,
        ) -> tuple[np.ndarray, np.ndarray]:
            tf = np.fft.rfftn(x * capacity)[modes]
            power = np.bincount(shell, weights=multiplicity * abs(tf) ** 2)[nonempty]
            return tf, power

        tf, P = co(field)
        _, Y = co(y)
        rel = np.array(
            [
                2
                * np.bincount(
                    labels, weights=mirror * np.real(tf.conj() * co(dx[..., k])[0])
                )[occupied]
                / np.maximum(P, 1e-15)
                for k in range(f.shape[-1])
            ]
        ).T
        ok = (Y > 1e-12) & (P > 1e-12)
        if not ok.any():
            continue
        # For q=P/Y the normalized ratio is alpha*q. Their worst relative
        # error is minimized at q=2/(1+alpha) with the inventory held fixed.
        alpha = (np.sum(y * c) / np.sum(field * c)) ** 2 if joint else 1.0
        t = np.clip(np.log((Y[ok] / P[ok]) * (2 / (1 + alpha))), -0.20, 0.20)
        inp = np.einsum(
            "ij,h->ijh", rel[ok], _spectral_factors(s, c, z, box, p)
        ).reshape(len(t), -1)
        xx.append(inp)
        yy.append(t)
        ww.append(np.full(len(t), 1 / len(t)))
        # Include spatial truth, balancing shell amplitude calibration with morphology.
        inds = np.flatnonzero((field > 0.04) & (field < 0.997))
        if len(inds):
            sel = inds[:: max(1, len(inds) // 128)]
            target = (y - field).ravel()[sel]
            name = np.einsum(
                "ij,h->ijh",
                dx.reshape(-1, dx.shape[-1])[sel],
                _spectral_factors(s, c, z, box, p),
            ).reshape(len(sel), -1)
            xx.append(name)
            yy.append(target)
            ww.append(np.full(len(sel), 0.7 / len(sel)))
    if not xx:
        raise ValueError(
            "No nonzero fluctuation spectra at a resolved neutral fraction for calibration"
        )
    x = np.concatenate(xx)
    y = np.concatenate(yy)
    w = np.concatenate(ww)
    beta = np.zeros(x.shape[1])
    for _ in range(8):
        robust = w / np.maximum(1, np.abs(x @ beta - y) / 0.035)
        beta = np.linalg.solve(
            (x.T * robust) @ x
            + reg * sum(ww_i.sum() for ww_i in ww) * np.eye(x.shape[-1]),
            (x.T * robust) @ y,
        )
    return beta.reshape(-1, 3)


def _spectral_apply(
    beta: np.ndarray,
    field: np.ndarray,
    s: np.ndarray,
    c: np.ndarray,
    z: float,
    box: float,
    p: int,
) -> np.ndarray:
    if field.min() == 1 or field.max() == 0:
        return field
    f, logits, u, low = _spectral_context(field, s, c, z, box, p)
    delta = f @ (beta @ _spectral_factors(s, c, z, box, p))
    return low + _capped_odds(
        logits + delta.clip(-1, 1), u, c, np.average(field - low, weights=c)
    )


def _propose(
    model: dict,
    s: np.ndarray,
    c: np.ndarray,
    *,
    redshift: float,
    box_len: float,
    periods: int = 8,
) -> tuple[np.ndarray, dict]:
    """Roll out a trained neutral field from native source, capacity and geometry."""
    if model.get("schema") != SCHEMA:
        raise ValueError("Expected a native neural trajectory checkpoint")
    s, c = np.asarray(s, np.float64), np.asarray(c, np.float64)
    norm_s = None
    prev = hist = np.ones_like(c)
    for k, raw, audit, upper in _stage_inputs(
        model["parent"], s, c, redshift, box_len, periods, model["stages"]
    ):
        if norm_s is None:
            norm_s = s / c.mean()
        if audit["mass_xhi"] in (0.0, 1.0):
            field = raw
        else:
            cols = _features(
                norm_s,
                c,
                prev,
                hist,
                raw,
                upper,
                k,
                redshift,
                box_len,
                periods,
                directional=model.get("directional", False),
                continuous=model.get("continuous", False),
            )
            field = _update(
                model["readout"],
                cols,
                raw,
                upper,
                prev,
                c,
                audit["mass_xhi"],
                continuous=model.get("continuous", False),
            )
            del cols
        prev, hist = field, raw
    if "spectral" in model:
        prev = _spectral_apply(
            np.asarray(model["spectral"]), prev, s, c, redshift, box_len, periods
        )
    atoms = c.sum(dtype=np.longdouble)
    emitted = s.sum(dtype=np.longdouble)
    ionized = ((1.0 - prev) * c).sum(dtype=np.longdouble)
    rel = abs(emitted - ionized - audit["predicted_unabsorbed"]) / (
        emitted if emitted else atoms
    )
    return prev, {
        **audit,
        "field_name": "latent_trajectory",
        "model_sha256": model["sha256"],
        "mass_xhi": float(np.sum(prev * c, dtype=np.longdouble) / atoms),
        "volume_xhi": float(prev.mean()),
        "predicted_absorbed": float(ionized),
        "relative_photon_residual": float(rel),
    }


def _between(proposal, below, above, c, mass):
    """Project a proposal into a nested pair of fields at fixed neutral mass."""
    span = np.maximum(above - below, 0.0)
    target = mass - np.average(below, weights=c)
    if target <= 0:
        return below
    residual = np.clip(proposal - below, 0, span)
    if abs(np.average(residual, weights=c) - target) < 2e-15:
        return np.minimum(above, below + residual)
    return np.minimum(above, below + _project(residual, span, c, target))


def predict_scales(model, s, c, scales, *, redshift, box_len, periods=8):
    """Yield predictions in caller order, sharing only fixed physical dose knots.

    Each bisection node is a bounded neural prediction for this source shape.
    Its interval is fixed before seeing any query. Interpolate by the remaining
    neutral mass, keeping dose order even as the inventory saturates.
    """
    from . import island_learned_inventory as inventory

    if model.get("schema") != SCHEMA or model.get("decoder") != "ordered-dose-v1":
        raise ValueError("Expected an ordered neural trajectory checkpoint")
    s, c = inventory._fields(s, c)
    if (
        not isinstance(periods, (np.integer, int))
        or isinstance(periods, (bool, np.bool_))
        or not 1 <= periods <= 24
    ):
        raise ValueError("Expected an integral path length from 1 to 24 box lengths")
    geom = {
        "redshift": float(redshift),
        "box_len": float(box_len),
        "periods": int(periods),
    }
    atoms = c.sum(dtype=np.longdouble)
    energy = s.sum(dtype=np.longdouble) / atoms
    unit = np.asarray(s / energy, float) if energy else s
    # A binary tree up to 2 photons/H matches the reserve head's resolved
    # domain. The all-ionized end is a lower bound, not a reference label.
    zero, one = np.zeros_like(c), np.ones_like(c)
    cache = {0.0: (one, 1.0)}

    # A single reserve curve suffices for every node of this fixed source shape.
    head = model.get("geometry", {}).get(
        "response_inventory", model["parent"]["inventory"]
    )
    if "geometry" in model:
        from .island_geometry_model import propose

        exposure = {}
        if ("exposure" in model["geometry"] or "activation" in head) and energy > 0:
            from . import island_exposure

            exposure["context"] = island_exposure.prepare(s, c, **geom)
        options = {"exposure": exposure.get("context")} if "activation" in head else {}
        xs, ys, _ = inventory.curve(head, s, c, **geom, **options)

    def budget(source):
        if "geometry" in model:
            energy_at_scale = float(source.sum(dtype=np.longdouble) / atoms)
            return inventory._mass_at(head, source, c, xs, ys, energy_at_scale, **geom)
        return inventory.predict_mass(head, source, c, **geom)

    def node(e, left, right):
        if e not in cache:
            src = unit * e
            high, low = left[0], right[0]
            m, _ = budget(src)
            if m == 0:
                value = zero
            elif m == 1:
                value = one
            else:
                if "geometry" in model:
                    proposal = propose(model, src, c, m, **geom, **exposure)
                else:
                    proposal, _ = _propose(model, src, c, **geom)
                high = np.minimum(high, local_bound(src, c, redshift, box_len))
                value = _between(proposal, low, high, c, m)
                if abs(np.average(value, weights=c) - m) > 1e-11:
                    raise ValueError("Infeasible dose ordering at neural knot")
            cache[e] = value, m
        return cache[e]

    for scale in scales:
        if not np.isfinite(scale) or scale < 0:
            raise ValueError("Invalid source amplitude")
        source = s * float(scale)
        emitted = source.sum(dtype=np.longdouble)
        e = float(emitted / atoms)
        mass, reserve = budget(source)
        if mass in (0.0, 1.0):
            field = np.full_like(c, mass)
        else:
            a, b = 0.0, 2.0
            left, right = cache[0.0], node(b, cache[0.0], (zero, 0.0))
            while b - a > 1 / 128 and a < e < b:
                mid = (a + b) / 2
                middle = node(mid, left, right)
                if e < mid:
                    b, right = mid, middle
                else:
                    a, left = mid, middle
            high, m0 = left
            low, m1 = right
            weight = np.clip((mass - m1) / (m0 - m1), 0, 1) if m0 > m1 else 0.0
            interp = low + weight * (high - low)
            cap = np.minimum(high, local_bound(source, c, redshift, box_len))
            field = _between(interp, np.minimum(low, cap), cap, c, mass)
        neutral = float(np.sum(field * c, dtype=np.longdouble) / atoms)
        if abs(neutral - mass) > 1e-11 or np.any((field < 0) | (field > 1)):
            raise ValueError("Ordered trajectory violates the neutral budget")
        absorbed = ((1 - field) * c).sum(dtype=np.longdouble)
        unabsorbed = reserve * atoms
        rel = abs(emitted - absorbed - unabsorbed) / (emitted if emitted else atoms)
        yield (
            field,
            {
                **geom,
                "model_sha256": model["sha256"],
                "field_name": (
                    "response"
                    if "response_inventory" in model.get("geometry", {})
                    else "geometry"
                    if "geometry" in model
                    else "continuous"
                ),
                "predicted_unabsorbed": float(unabsorbed),
                "unabsorbed_per_H": reserve,
                "predicted_absorbed": float(absorbed),
                "emitted_per_H": e,
                "mass_xhi": neutral,
                "volume_xhi": float(field.mean()),
                "relative_photon_residual": float(rel),
            },
        )


def predict(
    model: dict,
    s: np.ndarray,
    c: np.ndarray,
    *,
    redshift: float,
    box_len: float,
    periods: int = 8,
) -> tuple[np.ndarray, dict]:
    """Roll out a native neural trajectory with the checkpoint's dose decoder."""
    geom = {"redshift": redshift, "box_len": box_len, "periods": periods}
    if model.get("continuous"):
        return next(predict_scales(model, s, c, (1.0,), **geom))
    return _propose(model, s, c, **geom)


def _loss_weights(y, raw, k, continuous):
    # Dense and faint fronts contribute, including confident neutral grids.
    wt = 0.2 + np.sqrt(y * (1 - y)) + 0.45 * np.exp(-(((y - 0.9) / 0.1) ** 2))
    if continuous:
        wt += 0.22 * np.minimum(1, abs(y - raw) / 0.15) + 0.20 * np.exp(
            -(((raw - 0.9) / 0.1) ** 2)
        )
    wt *= 1.4 if k == 32 else 0.8
    return wt


def _training_cells(rng, inside, y, raw, dose):
    """Keep a broad sample and reserve space for rare, badly predicted fronts."""
    limit = 16384 if dose == 32 else 4096
    if len(inside) <= limit:
        return inside
    truth, proposal = y.flat[inside], raw.flat[inside]
    missed = (truth > 0.9) & (proposal <= 0.9)
    false = (truth <= 0.9) & (proposal > 0.9)
    hard = (abs(truth - proposal) > 0.25) & ~(missed | false)
    selected = np.zeros(len(inside), bool)
    for region in (missed, false, hard):
        candidates = np.flatnonzero(region)
        take = min(len(candidates), limit // 12)
        selected[rng.choice(candidates, take, replace=False)] = True
    selected[
        rng.choice(np.flatnonzero(~selected), limit - selected.sum(), replace=False)
    ] = True
    return inside[selected]


def _fit_model(x: np.ndarray, y: np.ndarray, weight: np.ndarray, epochs: int) -> dict:
    mu = x.mean(axis=0)
    sd = np.maximum(x.std(axis=0), 0.025)
    x = np.clip((x - mu) / sd, -8, 8)
    scale = 8.0
    config = {
        "hidden_layer_sizes": (64, 32),
        "activation": "relu",
        "alpha": 0.08,
        "batch_size": 512,
        "learning_rate_init": 0.0016,
        "random_state": 86271,
        "max_iter": epochs,
        "early_stopping": False,
        "tol": 0.00004,
        "n_iter_no_change": 6,
    }
    target = (scale * y).astype(np.float32)
    try:
        from sklearn.neural_network import MLPRegressor
    except ImportError:
        MLPRegressor = None
    metadata = {}
    if (
        MLPRegressor is None
        or "sample_weight" not in inspect.signature(MLPRegressor.fit).parameters
    ):
        from .island_weighted_mlp import fit_weighted_relu

        weights, bias = fit_weighted_relu(x, target, weight, **config)
        metadata["optimizer_backend"] = "numpy"
    else:
        model = MLPRegressor(**config)
        model.fit(x, target, sample_weight=weight)
        weights, bias = model.coefs_, model.intercepts_
    return {
        **metadata,
        "mean": mu.tolist(),
        "scale": sd.tolist(),
        "target_scale": scale,
        "weights": [w.tolist() for w in weights],
        "bias": [b.tolist() for b in bias],
    }


def fit(
    parent: dict,
    trajectories: Iterable[dict] | Callable[[], Iterable[dict]],
    *,
    training_seeds: Iterable[int],
    stages: Sequence[int] = STAGES,
    epochs: int = 40,
    directional: bool = True,
    continuous: bool = False,
) -> dict:
    """Distil cumulative neutral-fraction fields into a shared neural update.

    Parameters
    ----------
    parent
        The immutable native CNN and inventory checkpoint.
    trajectories
        Rows with seed, source, capacity, geometry, cumulative dose indices and
        neutral fractions. Final-only rows can supplement the trajectories.
        A callable yielding fresh rows on each pass keeps only one full coeval in
        memory and is preferred at production resolutions. One-shot iterators
        cache their inputs and proposed stages in memory.
    training_seeds
        Explicit seeds admitted to the fit.
    stages, epochs, directional
        Cumulative dose indices, maximum neural-fit epochs per pass, and whether
        to include direction-sensitive features of the propagating front.
    continuous
        Fit smooth confidence channels, stratify boundary examples, calibrate
        both spectra and decode on shared absolute photon-dose knots.
    """
    base._verify(parent)
    stages = tuple(int(k) for k in stages)
    if (
        not stages
        or stages[-1] != 32
        or sorted(set(stages)) != list(stages)
        or stages[0] <= 0
    ):
        raise ValueError("Expected increasing cumulative dose indices ending at 32")
    allowed = set(map(int, training_seeds))
    if epochs < 1:
        raise ValueError("Expected a positive number of training epochs")
    used = set()

    def prepared(rows: Iterable[dict]) -> Iterator[tuple]:
        for r in rows:
            seed = int(r["seed"])
            if seed not in allowed:
                raise ValueError("Unregistered trajectory training seed")
            s, c = np.asarray(r["s"], np.float64), np.asarray(r["c"], np.float64)
            z, box, periods = (
                float(r["redshift"]),
                float(r["box_len"]),
                int(r["periods"]),
            )
            truth = (
                dict(zip(map(int, r["stages"]), r["xhi_stages"], strict=True))
                if "stages" in r
                else {32: r["xhi"]}
            )
            if 32 not in truth or any(
                a.shape != s.shape
                or not np.isfinite(a).all()
                or a.min() < 0
                or a.max() > 1
                for a in truth.values()
            ):
                raise ValueError("Invalid neutral trajectory training target")
            proposals = list(_stage_inputs(parent, s, c, z, box, periods, stages))
            used.add(seed)
            yield s / c.mean(), c, z, box, periods, truth, proposals

    if callable(trajectories):

        def replay() -> Iterator[tuple]:
            return prepared(trajectories())
    else:
        cached = list(prepared(trajectories))

        def replay() -> Iterator[tuple]:
            return iter(cached)

    head = None
    for _ in range(2):
        rng = np.random.default_rng(99157)
        xparts, yparts, wparts = [], [], []
        for source, c, z, box, periods, truth, props in replay():
            prev = hist = np.ones_like(c)
            for k, raw, audit, u in props:
                if audit["mass_xhi"] in (0.0, 1.0):
                    prev, hist = raw, raw
                    continue
                cols = _features(
                    source,
                    c,
                    prev,
                    hist,
                    raw,
                    u,
                    k,
                    z,
                    box,
                    periods,
                    directional=directional,
                    continuous=continuous,
                )
                if k in truth:
                    y = np.asarray(truth[k])
                    inside = np.flatnonzero((u > 0.005) & ((raw > 0.005) | (y > 0.005)))
                    if inside.size:
                        limit = 850 if k == 32 else 380
                        if continuous:
                            indices = _training_cells(rng, inside, y, raw, k)
                        else:
                            indices = rng.choice(
                                inside, min(limit, len(inside)), replace=False
                            )
                        r = _angle(y, u) - _angle(raw, u)
                        xparts.append(cols[indices])
                        yparts.append(r.flat[indices])
                        wt = _loss_weights(y, raw, k, continuous)
                        wparts.append(wt.flat[indices])
                if head is None:
                    prev = 0.72 * raw + 0.28 * truth[k] if k in truth else raw
                else:
                    prev = _update(
                        head,
                        cols,
                        raw,
                        u,
                        prev,
                        c,
                        audit["mass_xhi"],
                        continuous=continuous,
                    )
                hist = raw
                del cols
        if not xparts:
            raise ValueError("No partially neutral labelled training fields")
        head = _fit_model(
            np.concatenate(xparts),
            np.concatenate(yparts),
            np.concatenate(wparts),
            epochs,
        )
    payload = {
        "schema": SCHEMA,
        "directional": directional,
        "parent": parent,
        "readout": head,
        "stages": list(stages),
        "training_seeds": sorted(used),
    }
    if continuous:
        # Dampen overconfident corrections at application time. The held-out
        # spectral calibration sees this same gain and the full ordered decoder.
        head["gain"] = 0.8
        payload.update(continuous=True, decoder="ordered-dose-v1")
    return {**payload, "sha256": base._digest(payload)}


def calibrate(
    model: dict, samples: Iterable[dict], *, regularization: float = 0.002
) -> dict:
    """Fit an island-mask-preserving spectral readout on additional independent training fields."""
    if model.get("schema") != SCHEMA or "spectral" in model or regularization <= 0:
        raise ValueError(
            "Expected a fitted, uncalibrated trajectory model and positive regularization"
        )
    forbidden = set(model["training_seeds"])
    forbidden.update(model["parent"]["inventory"]["training_seeds"])
    forbidden.update(model["parent"]["field"]["training_seeds"])
    seen = set()
    calibration_ic = set()

    def records():
        for row in samples:
            seed = int(row["seed"])
            if seed in forbidden:
                raise ValueError(
                    "Spectral calibration overlaps spatial or inventory training seeds"
                )
            seen.add(seed)
            if row.get("ic"):
                calibration_ic.add(row["ic"])
            s, c = np.asarray(row["s"], np.float64), np.asarray(row["c"], np.float64)
            z, box, periods = (
                float(row["redshift"]),
                float(row["box_len"]),
                int(row["periods"]),
            )
            if "stages" in row:
                if int(row["stages"][-1]) != 32:
                    raise ValueError(
                        "Spectral calibration requires a full emission trajectory"
                    )
                truth = row["xhi_stages"][-1]
            else:
                truth = row["xhi"]
            if (
                not np.isfinite(truth).all()
                or truth.shape != c.shape
                or truth.min() < 0
                or truth.max() > 1
            ):
                raise ValueError("Invalid spectral calibration target")
            field, _ = predict(model, s, c, redshift=z, box_len=box, periods=periods)
            yield field, truth, s, c, z, box, periods

    beta = _spectral_fit(
        records(), reg=regularization, joint=model.get("continuous", False)
    )
    payload = {key: value for key, value in model.items() if key != "sha256"}
    if model.get("continuous"):
        payload["spectral_initial_conditions"] = sorted(calibration_ic)
    payload.update(
        spectral=beta.tolist(),
        spectral_training_seeds=sorted(seen),
        regularization=regularization,
    )
    return {**payload, "sha256": base._digest(payload)}


def _verify(model: dict) -> None:
    if model.get("schema") != SCHEMA or model.get("sha256") != base._digest(
        {key: value for key, value in model.items() if key != "sha256"}
    ):
        raise ValueError("Invalid neutral trajectory checkpoint checksum")
    base._verify(model["parent"])


def load(path: Path | str) -> dict:
    """Load and verify a self-contained temporal emulator checkpoint."""
    model = json.loads(Path(path).read_text())
    _verify(model)
    return model


def save(path: Path | str, model: dict) -> None:
    """Save the trained parent, recurrent update and optional spectral calibration atomically."""
    _verify(model)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", dir=path.parent, encoding="utf-8", delete=False
    ) as temp:
        json.dump(model, temp, separators=(",", ":"), sort_keys=True, allow_nan=False)
    Path(temp.name).replace(path)


def main(argv: list[str] | None = None) -> None:
    """Forecast xHI and the photon budget of a native cube using frozen temporal weights."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--redshift", type=float, required=True)
    parser.add_argument("--box-len", type=float, required=True)
    parser.add_argument("--periods", type=int, default=8)
    args = parser.parse_args(argv)
    if args.output.resolve() in {args.input.resolve(), args.model.resolve()}:
        parser.error("Forecast output must be distinct from weights and inputs")
    with np.load(args.input, allow_pickle=False) as native:
        keys = next(
            (
                pair
                for pair in (("s", "c"), ("source", "capacity"))
                if set(pair) <= set(native.files)
            ),
            None,
        )
        if keys is None:
            parser.error("Native archive requires s,c or source,capacity")
        xhi, audit = predict(
            load(args.model),
            native[keys[0]],
            native[keys[1]],
            redshift=args.redshift,
            box_len=args.box_len,
            periods=args.periods,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=args.output.parent, delete=False) as temp:
        np.savez(temp, xHI=xhi, diagnostics=json.dumps(audit, allow_nan=False))
    Path(temp.name).replace(args.output)


if __name__ == "__main__":
    main()
