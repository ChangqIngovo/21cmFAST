"""Spatial correction for a frozen native CNN, with an exact hydrogen budget.

The same 109 channels are shared across exposure levels. Gaussian fields
measure local supply, periodic stencils measure co-located sources and
opacity, and face-aligned square averages distinguish narrow and broad
openings. Every spatial operator is a fixed convolution or a shifted
pointwise product. There is no transport state or angular quadrature.
"""

from collections.abc import Callable, Iterable
from itertools import product

import numpy as np
from scipy.ndimage import gaussian_filter, uniform_filter1d

from . import island_distilled_emulator as base
from . import island_latent_trajectory as trajectory

_SCHEMA = "neutral-shadow-readout-v1"
_STAGES = (16, 24, 28, 31, 32)
_CHANNELS = 109


def _log(x):
    return np.log1p(6 * np.maximum(0, x))


def _aperture(a, width, axis):
    """Average over one square normal to the selected axis."""
    for j in range(3):
        if axis != j:
            a = uniform_filter1d(a, width, j, mode="wrap")
    return a


def _shell(x, incoming, direct, clear, thin, light, ring):
    """Pool every signed lattice displacement in one cubic symmetry orbit."""
    total = [np.zeros_like(x) for _ in range(13)]
    peak_light, peak_neutral = np.zeros_like(x), np.zeros_like(x)
    count = 0
    for direction in product((-1, 0, 1), repeat=3):
        if sum(j * j for j in direction) != ring:
            continue
        count += 1

        def shifted(field, offset=1, d=direction):
            return np.roll(field, tuple(offset * j for j in d), (0, 1, 2))

        b1, b2, b3 = (shifted(clear, k) for k in (1, 2, 3))
        donor = shifted(direct)
        partial = shifted(thin)
        near = shifted(light[0], 2)
        middle = shifted(light[1], 3)
        far = shifted(light[2], 5)
        face = shifted(x)
        open_side = b1 * (near + b2 * (middle + b3 * far))
        np.maximum(peak_light, open_side, out=peak_light)
        np.maximum(peak_neutral, face, out=peak_neutral)
        for acc, value in zip(
            total,
            (
                face,
                face**2,
                shifted(incoming),
                b1,
                b1 * b2,
                donor,
                donor**2,
                partial,
                partial * near,
                b1 * near,
                b1 * b2 * middle,
                b1 * b2 * b3 * far,
                open_side * shifted(x, -1),
            ),
            strict=True,
        ):
            acc += value
    for j, value in enumerate(total):
        yield value / count if j < 5 else _log(value / count)
    yield _log(peak_light)
    yield peak_neutral


def _faces(x, density, p, incoming, direct, clear, thin):
    """Measure the angular extent of illumination through wider openings."""
    total = [np.zeros_like(x) for _ in range(16)]
    maxima = [np.zeros_like(x) for _ in range(4)]
    ionized = (1 - x) * density
    for axis in range(3):
        p3, p5, p7 = (_aperture(p, k, axis) for k in (3, 5, 7))
        d3 = _aperture(direct, 3, axis)
        b3, b5 = (_aperture(clear, k, axis) for k in (3, 5))
        t3 = _aperture(thin, 3, axis)
        for sign in (-1, 1):

            def shifted(field, offset=1, direction=sign, ax=axis):
                return np.roll(field, offset * direction, ax)

            b, v = shifted(clear), shifted(thin)
            b2, b_next, b4 = shifted(b3, 2), shifted(b3, 3), shifted(b5, 4)
            r2, r3, r4, r6 = (
                shifted(p3, 2),
                shifted(p5, 3),
                shifted(p7, 4),
                shifted(p7, 6),
            )
            f1, f2 = b * shifted(d3), b * r2
            f3 = b * b2 * r3
            deep = b * b2 * b_next
            f4, f6 = deep * r4, deep * b4 * r6
            light = f1 + f2 + f3 + f4 + f6
            diffuse = v * (r2 + shifted(t3, 2) * (r3 + shifted(t3, 3) * r4))
            front, opposing = shifted(incoming), shifted(x, -1)
            for acc, value in zip(
                total,
                (
                    f1,
                    f2,
                    f3,
                    f4,
                    f6,
                    light / density,
                    diffuse / density,
                    front * opposing,
                    deep,
                    deep * b4,
                    b * opposing,
                    light * opposing,
                    b * shifted(d3, 2),
                    deep * shifted(d3, 3),
                    b * shifted(ionized),
                    v * r2,
                ),
                strict=True,
            ):
                acc += value
            for acc, value in zip(maxima, (light, diffuse, deep, front), strict=True):
                np.maximum(acc, value, out=acc)
    for value in total:
        yield _log(value / 6)
    for value in maxima:
        yield _log(value)


def _features(s, c, raw, upper, indices=None):
    """Build selected training rows or the complete inference matrix in float32."""
    mean = c.mean()
    density = np.asarray(c / mean, np.float32)
    p = np.asarray(s / mean, np.float32)
    x = np.asarray(raw, np.float32)
    u = np.asarray(upper, np.float32)
    direct = np.maximum(p - density, 0)
    neutral = density * x
    incoming = np.maximum(0, u - x) * density
    # Smooth openness proxies, in units of mean cell density. Two scales
    # distinguish fully exposed, transitional and deeply embedded fronts.
    clear, thin = np.exp(-20 * neutral), np.exp(-4 * neutral)
    rows = x.size if indices is None else len(indices)
    columns = np.empty((rows, _CHANNELS), np.float32)
    index = 0

    def append(fields):
        nonlocal index
        for field in fields:
            columns[:, index] = (
                field.ravel() if indices is None else field.flat[indices]
            )
            index += 1

    append(
        (
            x,
            u,
            np.log(density),
            _log(p),
            np.sqrt(p / (p + 0.1)),
            u - x,
            np.sqrt(np.maximum(u - x, 0)),
            _log(incoming),
            clear,
            thin,
            np.full_like(x, p.mean()),
            np.full_like(x, x.mean()),
        )
    )
    for width in (0.65, 1.4, 2.8, 5.6):

        def smooth(a, sigma=width):
            return gaussian_filter(a, sigma, mode="wrap")

        sc, sp, sx = smooth(density), smooth(p), smooth(neutral)
        sd = smooth(direct)
        append(
            (
                sx / sc,
                smooth(clear),
                smooth(incoming) / sc,
                np.log(sc),
                _log(sp),
                _log(sd),
                _log(sd / (sx + 0.07)),
                _log(sp / sc),
            )
        )
    light = [gaussian_filter(p, sig, mode="wrap") for sig in (0.55, 1.15, 1.75)]
    for ring in (1, 2, 3):
        append(_shell(x, incoming, direct, clear, thin, light, ring))
    append(_faces(x, density, p, incoming, direct, clear, thin))
    assert index == _CHANNELS
    return columns


def apply(head: dict, s, c, raw, upper, mass: float) -> np.ndarray:
    """Correct one CNN proposal while preserving its assigned mass and local bounds."""
    if head.get("schema") != _SCHEMA:
        raise ValueError("Expected a neutral shadow readout")
    if mass in (0.0, 1.0):
        return np.full_like(c, mass, dtype=np.float64)
    return trajectory._update(
        head, _features(s, c, raw, upper), raw, upper, upper, c, mass, continuous=True
    )


def fit(
    parent: dict,
    trajectories: Iterable[dict] | Callable[[], Iterable[dict]],
    *,
    training_seeds: Iterable[int],
    epochs: int = 24,
    gain: float = 0.35,
) -> dict:
    """Learn an angle residual on trajectories disjoint from the frozen CNN fit.

    Prefix labels use the native source rescaled to each exposure. All features
    come from the rescaled input and its matching CNN prediction. One pass
    streams the cubes and retains a bounded cell sample per exposure.
    """
    base._verify(parent)
    if type(epochs) is not int or epochs < 1 or not 0 <= gain <= 1:
        raise ValueError("Invalid shadow training schedule or gain")
    allowed = set(map(int, training_seeds))
    frozen = set(parent["field"]["training_seeds"])
    rng = np.random.default_rng(2026)
    used = set()
    inputs, targets, weights = [], [], []
    for row in trajectories() if callable(trajectories) else trajectories:
        seed = int(row["seed"])
        if seed not in allowed:
            raise ValueError("Unregistered shadow training seed")
        if seed in frozen:
            raise ValueError("Shadow training overlaps CNN training seeds")
        s, c = (np.asarray(row[k], np.float64) for k in ("s", "c"))
        z, box, periods = row["redshift"], row["box_len"], row["periods"]
        truth = dict(zip(row["stages"], row["xhi_stages"], strict=True))
        if 32 not in truth:
            raise ValueError("Shadow training requires the final exposure")
        used.add(seed)
        for dose in _STAGES:
            if dose not in truth:
                continue
            y = np.asarray(truth[dose], np.float64)
            if (
                y.shape != c.shape
                or not np.isfinite(y).all()
                or np.any((y < 0) | (y > 1))
            ):
                raise ValueError("Invalid neutral trajectory training target")
            source = s * (dose / 32)
            raw, _ = base.predict(
                parent, source, c, redshift=z, box_len=box, periods=periods
            )
            upper = trajectory.local_bound(source, c, z, box)
            inside = np.flatnonzero((upper > 0.005) & ((raw > 0.005) | (y > 0.005)))
            if not len(inside):
                continue
            cells = trajectory._training_cells(rng, inside, y, raw, dose)
            inputs.append(_features(source, c, raw, upper, cells))
            angle_error = trajectory._angle(y, upper) - trajectory._angle(raw, upper)
            targets.append(angle_error.flat[cells])
            weight = trajectory._loss_weights(y, raw, dose, True)
            weights.append(weight.flat[cells])
    if not inputs:
        raise ValueError("No partially neutral shadow training fields")
    head = trajectory._fit_model(
        np.concatenate(inputs), np.concatenate(targets), np.concatenate(weights), epochs
    )
    return {
        **head,
        "schema": _SCHEMA,
        "gain": float(gain),
        "training_seeds": sorted(used),
        "training_stages": list(_STAGES),
        "parent_sha256": parent["sha256"],
    }
