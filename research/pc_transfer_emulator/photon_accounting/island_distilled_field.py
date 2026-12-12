"""A periodic, cubic-symmetric convolutional emulator trained on neutral fields.

Inference uses only source and hydrogen grids, box geometry and fitted weights.
The network learns neighbouring-grid filters jointly across four residual layers.
An optional mass-weighted output constraint couples it to a separate photon head.
"""

from itertools import product

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import expit

from research.pc_analytic_emulator.late_candidate import local_bound

SCHEMA = "native-neutral-residual-cnn-v1"
_DILATIONS = (1, 2, 4, 1)
_WIDTH = 24


def _inputs(source, capacity, redshift, box_len, periods):
    s, c = (np.asarray(v, dtype=np.float64) for v in (source, capacity))
    if (
        s.ndim != 3
        or s.shape != c.shape
        or len(set(c.shape)) != 1
        or len(c) < 2
        or np.any(s < 0)
        or np.any(c <= 0)
        or not np.isfinite(s).all()
        or not np.isfinite(c).all()
        or not np.isfinite(redshift)
        or redshift < 0
        or not np.isfinite(box_len)
        or box_len <= 0
        or not np.isfinite(periods)
        or int(periods) != periods
        or periods <= 0
    ):
        raise ValueError("Invalid native source, hydrogen capacity or coeval geometry")
    return s, c


def _native(s, c, z, box, periods):
    upper = local_bound(s, c, z, box)
    density = c / c.mean()
    photons = s / c.mean()
    yield_per_h = float(photons.mean())
    donor = (photons - density * (1.0 - upper)).clip(0)
    vacant = density * upper
    channels = [
        upper,
        np.log(density),
        np.log1p(photons),
        np.log1p(donor),
        np.full(c.shape, np.log1p(yield_per_h)),
        np.full(c.shape, np.log(box / len(c) / 2.0)),
        np.full(c.shape, np.log((1 + z) / 7.5)),
        np.full(c.shape, np.log(periods / 8.0)),
    ]
    previous_gradient = None
    for sigma in (0.7, 1.4, 2.8, 5.6):
        emitted = gaussian_filter(donor, sigma, mode="wrap")
        available = gaussian_filter(vacant, sigma, mode="wrap")
        channels.extend(
            (
                np.log1p(emitted),
                np.log1p(available),
                np.log((emitted + 0.01) / (available + 0.01)),
            )
        )
        source_gradient = tuple(
            (np.roll(emitted, 1, axis=a) - np.roll(emitted, -1, axis=a))
            * (0.5 * sigma)
            / (0.1 + emitted)
            for a in range(3)
        )
        gas_gradient = tuple(
            (np.roll(available, 1, axis=a) - np.roll(available, -1, axis=a))
            * (0.5 * sigma)
            / (0.1 + available)
            for a in range(3)
        )
        channels.extend(
            (
                sum(g * g for g in source_gradient),
                sum(g * g for g in gas_gradient),
                sum(g * h for g, h in zip(source_gradient, gas_gradient, strict=True)),
            )
        )
        if previous_gradient is not None:
            channels.append(
                sum(
                    g * h
                    for g, h in zip(source_gradient, previous_gradient, strict=True)
                )
            )
        previous_gradient = source_gradient
    # Rotationally pooled native patches describe one-sided illumination,
    # which an isotropic mean cannot distinguish from a surrounding source.
    # These are fixed tensor shifts of Gaussian fields; no photons are marched.
    scales = (0.0, 0.7, 1.4)
    patch_donor = [
        gaussian_filter(donor, w, mode="wrap") if w else donor for w in scales
    ]
    patch_vacant = [
        gaussian_filter(vacant, w, mode="wrap") if w else vacant for w in scales
    ]
    for step in range(2):
        totals = [np.zeros_like(c) for _ in range(5)]
        max_shadowed = np.zeros_like(c)
        normalization = 0.0
        for direction in product((-1, 0, 1), repeat=3):
            norm2 = sum(d * d for d in direction)
            if norm2 == 0:
                continue
            short = tuple((step + 1) * d for d in direction)
            long = tuple(2 * off for off in short)
            near = np.roll(patch_donor[step], short, axis=(0, 1, 2))
            gap = np.roll(patch_vacant[step], short, axis=(0, 1, 2))
            far = np.roll(patch_donor[step + 1], long, axis=(0, 1, 2))
            outer = np.roll(patch_vacant[step + 1], long, axis=(0, 1, 2))
            open_fraction = (near + 0.1) / (near + gap + 0.2)
            shadowed = open_fraction * np.log1p(far)
            weight = 1.0 / norm2
            totals[0] += weight * np.log1p(near)
            totals[1] += weight * np.log1p(near) ** 2
            totals[2] += weight * shadowed
            totals[3] += weight * shadowed**2
            totals[4] += weight * open_fraction * np.log1p(outer)
            np.maximum(max_shadowed, shadowed, out=max_shadowed)
            normalization += weight
        channels.extend(value / normalization for value in totals)
        channels.append(max_shadowed)
    return np.stack(channels, axis=-1).astype(np.float32), upper


def _shell(h, step):
    neighbours = np.zeros_like(h)
    for axis in range(3):
        neighbours += np.roll(h, step, axis=axis)
        neighbours += np.roll(h, -step, axis=axis)
    return neighbours * np.float32(1 / 6) - h


def _weights(rng, channels):
    def random(m, n, strength=1.0):
        return (rng.normal(size=(m, n)) * (strength / np.sqrt(m))).astype(np.float32)

    weights = [random(channels, _WIDTH), np.zeros(_WIDTH, np.float32)]
    for _ in _DILATIONS:
        weights.extend(
            (
                random(_WIDTH, _WIDTH, 0.6),
                random(_WIDTH, _WIDTH, 0.6),
                random(_WIDTH, _WIDTH, 0.25),
                np.zeros(_WIDTH, np.float32),
            )
        )
    weights.extend((random(_WIDTH, 1), np.zeros(1, np.float32)))
    return weights


def _forward(x, weights, *, training=False):
    h = np.tanh(x @ weights[0] + weights[1])
    initial = h
    states = []
    for layer, dilation in enumerate(_DILATIONS):
        own, neighbour, edge_weight, bias = weights[2 + 4 * layer : 6 + 4 * layer]
        local = _shell(h, dilation)
        edge = _shell(h * h, dilation) - 2 * h * local
        increment = np.tanh(h @ own + local @ neighbour + edge @ edge_weight + bias)
        if training:
            states.append((h, local, edge, increment))
        h = h + increment
    logits = (h @ weights[-2] + weights[-1])[..., 0]
    if training:
        return logits, (initial, states, h)
    return logits


def _gradients(x, upper, truth, weights):
    logits, (initial, states, last) = _forward(x, weights, training=True)
    fraction = expit(logits)
    delta = upper * fraction - truth
    # The smooth absolute error controls the bulk; soft-label cross entropy
    # supplies a gradient when a grid is confidently on the wrong side.
    importance = 1.0 + 1.5 * np.exp(-0.5 * ((truth - 0.9) / 0.08) ** 2)
    grad = (
        importance
        * (
            delta
            * (upper * fraction * (1 - fraction))
            / np.sqrt(delta * delta + 0.02**2)
            + 0.18 * (upper * fraction - truth)
        )
        / np.maximum(np.sum(importance * (upper > 0.001)), 1.0)
    )
    return _backward(x, weights, (initial, states, last), grad)


def _backward(x, weights, cache, grad):
    """Reverse a cached CNN forward pass from a per-grid logit derivative."""
    initial, states, last = cache
    grad = grad[..., None]

    def flat(a):
        return a.reshape(-1, a.shape[-1])

    gradients = [None] * len(weights)
    gradients[-2:] = [flat(last).T @ flat(grad), flat(grad).sum(axis=0)]
    carry = grad @ weights[-2].T
    for layer in range(len(_DILATIONS) - 1, -1, -1):
        h, local, edge, increment = states[layer]
        j = 2 + 4 * layer
        dz = carry * (1.0 - increment**2)
        gradients[j : j + 4] = [
            flat(h).T @ flat(dz),
            flat(local).T @ flat(dz),
            flat(edge).T @ flat(dz),
            flat(dz).sum(axis=0),
        ]
        edge_gradient = dz @ weights[j + 2].T
        carry = (
            carry
            + dz @ weights[j].T
            - 2 * edge_gradient * local
            + _shell(dz @ weights[j + 1].T - 2 * edge_gradient * h, _DILATIONS[layer])
            + 2 * h * _shell(edge_gradient, _DILATIONS[layer])
        )
    dz = carry * (1.0 - initial**2)
    gradients[:2] = [flat(x).T @ flat(dz), flat(dz).sum(axis=0)]
    return gradients


def _training_cubes(x, upper, truth, rng):
    if len(upper) <= 20:
        yield x, upper.astype(np.float32), truth.astype(np.float32)
        return
    # Keep preprocessing on the full physical periodic box. Use loss only in
    # the centre of larger patches, so wrapping a cropped patch cannot reach
    # a supervised voxel through the four stencil layers.
    margin, side = sum(_DILATIONS), 24
    # Half of the patch centres remain uniformly distributed. Give rare
    # high-neutral fronts and small islands their own training samples.
    near_threshold = np.flatnonzero((truth >= 0.8) & (truth <= 0.98))
    strong = truth > 0.9
    neighbours = sum(
        np.roll(strong, shift, axis=axis).astype(np.int8)
        for axis in range(3)
        for shift in (-1, 1)
    )
    exposed_neutral = np.flatnonzero(strong & (neighbours <= 2))
    for sample in range(12):
        choices = near_threshold if sample < 9 else exposed_neutral
        if sample < 6 or not choices.size:
            start = rng.integers(0, len(upper), size=3)
        else:
            centre = np.unravel_index(rng.choice(choices), upper.shape)
            start = np.asarray(centre) - side // 2
        index = np.ix_(*[(s + np.arange(side)) % len(upper) for s in start])
        weight = np.zeros((side,) * 3, dtype=np.float32)
        weight[margin:-margin, margin:-margin, margin:-margin] = 1
        yield (
            x[index],
            upper[index].astype(np.float32) * weight,
            truth[index].astype(np.float32) * weight,
        )


def fit(samples, *, training_seeds, steps=14000):
    """Fit on (seed, source, capacity, teacher xHI, redshift, box, periods) records."""
    allowed = set(map(int, training_seeds))
    if type(steps) is not int or steps <= 0:
        raise ValueError("Training steps must be a positive integer")
    seen, cubes = set(), []
    rng = np.random.default_rng(384951)
    for seed, source, capacity, target, z, box, periods in samples:
        if int(seed) not in allowed:
            raise ValueError("Unexpected training realization")
        s, c = _inputs(source, capacity, z, box, periods)
        truth = np.asarray(target)
        if (
            truth.shape != c.shape
            or not np.isfinite(truth).all()
            or np.any((truth < 0) | (truth > 1))
        ):
            raise ValueError("Invalid training neutral fraction")
        x, upper = _native(s, c, z, box, periods)
        cubes.extend(_training_cubes(x, upper, truth, rng))
        seen.add(int(seed))
    if not cubes or seen != allowed:
        raise ValueError("Incomplete registered training set")
    weights = _weights(rng, cubes[0][0].shape[-1])
    mean = [np.zeros_like(w) for w in weights]
    var = [np.zeros_like(w) for w in weights]
    for t in range(1, steps + 1):
        if (t - 1) % len(cubes) == 0:
            order = rng.permutation(len(cubes))
        x, upper, truth = cubes[order[(t - 1) % len(cubes)]]
        gradients = _gradients(x, upper, truth, weights)
        rate = 0.0002 + 0.0018 * (1 + np.cos(np.pi * t / steps)) / 2
        for w, m, v, g in zip(weights, mean, var, gradients, strict=True):
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g * g
            w -= rate * (m / (1 - 0.9**t)) / (np.sqrt(v / (1 - 0.999**t)) + 1e-7)
    return {
        "schema": SCHEMA,
        "training_seeds": sorted(seen),
        "steps": steps,
        "weights": [a.tolist() for a in weights],
    }


def predict(model, source, capacity, *, redshift, box_len, periods=8, target_mass=None):
    """Predict per-grid xHI, optionally conserving a supplied scalar forecast."""
    if model.get("schema") != SCHEMA:
        raise ValueError("Unsupported native CNN weights")
    s, c = _inputs(source, capacity, redshift, box_len, periods)
    if target_mass is not None and (
        not np.isfinite(target_mass) or not 0 <= target_mass <= 1
    ):
        raise ValueError("Expected a mass-weighted neutral fraction in [0, 1]")
    if not s.any():
        if target_mass is not None and target_mass != 1:
            raise ValueError("A source-free box requires unit neutral mass")
        return np.ones_like(c)
    x, upper = _native(s, c, redshift, box_len, periods)
    weights = [np.asarray(w, dtype=np.float32) for w in model["weights"]]
    logits = _forward(x, weights).astype(np.float64)
    if target_mass is None:
        return upper * expit(logits)
    if target_mass > np.average(upper, weights=c) + 2e-12:
        raise ValueError("Target neutral mass exceeds the locally attainable bound")
    from .island_front_model import _capped_odds

    return _capped_odds(logits, upper, c, target_mass)
