"""Cubic-symmetric neural residual for cells near the neutral-island threshold.

Shared neural encoders pool each face, the variation between faces, and the
correlations of opposite faces. Only the two existing CNNs, the source and
capacity fields and their current post-calibration proposal enter inference.
"""

from functools import lru_cache

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import expit, logit

from research.pc_field_emulator.evaluation import _shell_geometry

from . import island_latent_trajectory as decoder

SCHEMA = "native-neutral-competition-v1"
_STAGES = (12, 16, 20, 24, 28, 30, 32)
_CHUNK = 32768


@lru_cache(maxsize=4)
def _shells(n, primary_only):
    mask, bins, multiplicity, _, _ = _shell_geometry(n, float(n))
    if primary_only:
        keep = bins + 0.5 <= n / 4
        mask[mask] = keep
        bins, multiplicity = bins[keep], multiplicity[keep]
    return mask, bins, multiplicity


def restore_power(target, field, upper, c, *, strength=1.0, primary_only=True):
    """Reduce the spectral change from an earlier fixed-mass neural prediction.

    The target is an inference-stage field at the same assigned mass. This
    routine never consults a reference spectrum. Project one radial power
    gradient onto mass-conserving increments and reduce its step size near
    local saturation and the core boundary. Raw and mean-normalized ratios
    coincide when the two fields share the same hydrogen inventory.
    """
    if not 0 <= strength <= 1:
        raise ValueError("Spectrum adjustment strength must lie in [0, 1]")
    if not strength or target is field or not np.any(field):
        return field
    mask, bins, multiplicity = _shells(len(c), primary_only)
    if not len(bins):
        return field
    rho = c / c.mean()

    def spectrum(a):
        z = np.fft.rfftn(a * rho)
        power = np.bincount(bins, weights=multiplicity * abs(z[mask]) ** 2)
        return z, power

    _, prior = spectrum(target)
    modes, power = spectrum(field)
    denom = np.maximum(power, 1e-14)
    modes[~mask] = 0
    modes[mask] *= ((power - prior) / denom**2)[bins]
    gradient = np.fft.irfftn(modes, s=c.shape, axes=(0, 1, 2))

    core = field > 0.9
    low = np.where(core, 0.9, 0.0)
    span = np.where(core, upper - 0.9, np.minimum(upper, 0.9))
    offset = field - low
    velocity = offset * (
        1 - np.divide(offset, span, out=np.zeros_like(field), where=span > 0)
    )
    velocity *= -np.expm1(-(((field - 0.9) / 0.04) ** 2))
    weight = rho**2 * velocity
    if weight.sum() <= 1e-16:
        return field
    direction = rho * (gradient - np.sum(weight * gradient) / weight.sum())
    sensitivity = np.sum(velocity * direction**2)
    if sensitivity <= 1e-50:
        return field
    step = np.sum((field - target) * rho * gradient) / sensitivity
    # At most half the available distance to either edge of this interval.
    step = np.clip(step, 0, 0.5 / np.max(abs(direction)))
    return field - strength * step * velocity * direction


def _indices(x, upper):
    return np.flatnonzero((x > 0.54) & (upper > 0.896))


def _features(s, c, x, upper, before, after, mass, redshift, selected):
    """Yield native centre and directional features without a cube of features."""
    if not len(selected):
        return
    n = len(c)
    rho = c / c.mean()
    light = s / c.mean()
    donor = np.maximum(light - rho, 0)
    opacity = rho * x
    spent = rho * (upper - x)
    clear = np.exp(-20 * opacity)
    partial = np.exp(-3 * opacity)
    difference = after - before
    confidence = expit((x - 0.9) / 0.022)
    near = gaussian_filter(donor, 0.72, mode="wrap")
    far = gaussian_filter(donor, 1.52, mode="wrap")

    def positive(v):
        return np.log1p(5 * np.maximum(v, 0))

    density = np.log(rho)
    source = np.log(0.01 + light)
    excess = positive(donor)
    transverse = (x, confidence, clear, donor, difference, spent, opacity)
    sums = {
        id(q): sum(np.roll(q, sign, axis) for axis in range(3) for sign in (-1, 1))
        for q in transverse
    }
    for start in range(0, len(selected), _CHUNK):
        idx = selected[start : start + _CHUNK]
        faces = np.empty((len(idx), 6, 34), np.float32)
        neighbours = np.empty((len(idx), 6), np.float64)
        for axis in range(3):
            stride = n ** (2 - axis)
            pos = idx // stride % n
            for j, sign in enumerate((-1, 1)):

                def move(k, step=sign, idx=idx, pos=pos, stride=stride):
                    return idx + (((pos - step * k) % n) - pos) * stride

                a, b, d, opposite = move(1), move(2), move(3), move(-1)

                def ring(q, i=a, ax_stride=stride):
                    at = i // ax_stride % n
                    left = i + (((at + 1) % n) - at) * ax_stride
                    right = i + (((at - 1) % n) - at) * ax_stride
                    return (sums[id(q)].flat[i] - q.flat[right] - q.flat[left]) * 0.25

                view = 2 * axis + j
                neighbours[:, view] = x.flat[a]
                aperture = clear.flat[a]
                f2, f4 = near.flat[b], far.flat[move(4)]
                faces[:, view, :] = np.column_stack(
                    (
                        x.flat[a],
                        x.flat[b],
                        x.flat[d],
                        upper.flat[a],
                        difference.flat[a],
                        abs(difference.flat[a]),
                        before.flat[a] - x.flat[a],
                        difference.flat[b],
                        spent.flat[a],
                        density.flat[a],
                        density.flat[b],
                        source.flat[a],
                        excess.flat[a],
                        excess.flat[b],
                        aperture,
                        clear.flat[b],
                        partial.flat[a],
                        ring(x),
                        ring(confidence),
                        ring(clear),
                        ring(spent),
                        ring(opacity),
                        ring(difference),
                        positive(ring(donor)),
                        positive(ring(donor, b)),
                        positive(f2),
                        positive(f4),
                        positive(aperture * f2),
                        positive(aperture * clear.flat[b] * f4),
                        aperture * confidence.flat[opposite],
                        spent.flat[a] * x.flat[opposite],
                        confidence.flat[a],
                        confidence.flat[opposite],
                        confidence.flat[b],
                    )
                )
        top = np.sort(neighbours, axis=1)[:, ::-1]
        centre = np.column_stack(
            (
                x.flat[idx],
                upper.flat[idx],
                before.flat[idx] - x.flat[idx],
                after.flat[idx] - x.flat[idx],
                abs(difference.flat[idx]),
                density.flat[idx],
                source.flat[idx],
                spent.flat[idx],
                np.sqrt(np.maximum(0, upper.flat[idx] - x.flat[idx])),
                np.full(len(idx), redshift),
                np.full(len(idx), mass),
                np.full(len(idx), n),
                *top[:, :3].T,
                neighbours.mean(1),
                neighbours.std(1),
                expit((0.9 - neighbours) / 0.027).prod(1),
            )
        ).astype(np.float32)
        yield idx, centre, faces


def _forward(params, centre, faces, training=False):
    """Use face permutations and reflections only through invariant moments."""
    w, b, a, c, g, f, v, offset = params
    flat = faces.reshape(-1, faces.shape[-1])
    y = np.tanh(flat @ w + b)
    h = np.tanh(y @ a + c)
    q = h.reshape(len(centre), 6, -1)
    avg = q.mean(1)
    spread = (q * q).mean(1) - avg**2
    pairs = (q[:, ::2] * q[:, 1::2]).mean(1) - avg**2
    combined = np.concatenate((centre, avg, spread, pairs), axis=1)
    hidden = np.tanh(combined @ g + f)
    out = (hidden @ v + offset).ravel()
    return (out, (flat, y, h, avg, combined, hidden)) if training else out


def _temperature(mass, n):
    return 0.02 * (0.43 + 1.15 * np.square(1 - mass)) * (1 + (n > 8) * 1.3)


def apply(head, s, c, raw, upper, mass, before, after, *, redshift):
    """Refine one knot after the aperture and before ordered interpolation."""
    if head.get("schema") != SCHEMA:
        raise ValueError("Invalid neural competition checkpoint")
    if not 0 < mass < 1:
        return raw
    idx = _indices(raw, upper)
    if not len(idx):
        return raw
    mu, su, mv, sv = (np.asarray(head[k], np.float32) for k in ("mu", "su", "mv", "sv"))
    models = [
        [np.asarray(w, np.float32) for w in weights] for weights in head["weights"]
    ]
    fraction = np.divide(raw, upper, out=np.zeros_like(raw), where=upper > 0)
    logits = logit(np.clip(fraction, 1e-11, 1 - 1e-11))
    for indices, centre, faces in _features(
        s, c, raw, upper, before, after, mass, redshift, idx
    ):
        isolation = centre[:, -1]
        a = np.clip((centre - mu) / su, -5, 5)
        b = np.clip((faces - mv) / sv, -5, 5)
        main, dense, detached = (_forward(model, a, b) for model in models)
        update = 0.5 * (
            (1 - isolation) * (main + dense) + isolation * (main + detached)
        )
        update = update * _temperature(mass, len(c))
        x = raw.flat[indices]
        velocity = np.maximum(0.035, x * (1 - fraction.flat[indices]))
        taper = np.exp(-(((x - 0.9) / 0.055) ** 2))
        logits.flat[indices] += np.clip(0.85 * update / velocity, -0.9, 0.9) * taper
    trial = decoder._capped_odds(logits, upper, c, mass)
    return restore_power(raw, trial, upper, c)


def _backward(params, state, derivative):
    """Differentiate pooled moments, including both ends of an opposite pair."""
    _, _, a, _, g, _, v, _ = params
    x, y, h, mean, combined, hidden = state
    grad = derivative[:, None]
    dr = (grad @ v.T) * (1 - hidden * hidden)
    width = h.shape[1]
    dm, ds, dp = np.split((dr @ g.T)[:, -3 * width :], 3, axis=1)
    dm -= 2 * mean * (ds + dp)
    q = h.reshape(-1, 6, width)
    opposite = h.reshape(-1, 3, 2, width)[:, :, ::-1, :].reshape(-1, 6, width)
    dh = (
        (dm[:, None, :] + 2 * q * ds[:, None, :] + 2 * opposite * dp[:, None, :]) / 6
    ).reshape(h.shape)
    dh *= 1 - h * h
    dy = (dh @ a.T) * (1 - y * y)
    return (
        x.T @ dy,
        dy.sum(0),
        y.T @ dh,
        dh.sum(0),
        combined.T @ dr,
        dr.sum(0),
        hidden.T @ grad,
        grad.sum(0),
    )


def _parameters(rng, nfaces, ncentre):
    def layer(inputs, outputs, amplitude=0.9):
        w = rng.standard_normal((inputs, outputs)) * amplitude / np.sqrt(inputs)
        return [w.astype(np.float32), np.zeros(outputs, np.float32)]

    return (
        layer(nfaces, 12) + layer(12, 12) + layer(ncentre + 36, 24) + layer(24, 1, 0.25)
    )


def _neighbours(mask):
    return sum(
        np.roll(mask, sign, axis).astype(np.int16)
        for axis in range(3)
        for sign in (-1, 1)
    )


def _examples(parent, records, allowed, used):
    """Stream labelled coevals and retain a bounded sample of exposed cells."""
    from . import island_aperture, island_geometry_model, island_learned_inventory

    rng = np.random.default_rng(129053)
    head = parent["geometry"]
    for row in records:
        seed = int(row["seed"])
        if seed not in allowed:
            raise ValueError("Unregistered competition training seed")
        s, c = island_learned_inventory._fields(row["s"], row["c"])
        geom = {k: row[k] for k in ("redshift", "box_len", "periods")}
        inventory = head["response_inventory"]
        xs, ys, _ = island_learned_inventory.curve(inventory, s, c, **geom)
        used.add(seed)
        for dose, y in zip(row["stages"], row["xhi_stages"], strict=True):
            if dose not in _STAGES:
                continue
            if (
                y.shape != c.shape
                or not np.isfinite(y).all()
                or np.any((y < 0) | (y > 1))
            ):
                raise ValueError("Invalid neutral training target")
            source = s * (int(dose) / 32)
            energy = float(source.sum(dtype=np.longdouble) / c.sum(dtype=np.longdouble))
            mass, _ = island_learned_inventory._mass_at(
                inventory, source, c, xs, ys, energy, **geom
            )
            if not 0.005 < mass < 0.97:
                continue
            raw, upper, pieces, native = island_geometry_model._components(
                parent, source, c, mass, **geom
            )
            before, after = pieces
            raw = island_geometry_model._front(
                parent, raw, upper, pieces, native, c, mass
            )
            del native
            x = island_aperture.apply(
                head["aperture"],
                source,
                c,
                raw,
                upper,
                mass,
                before,
                after,
                redshift=geom["redshift"],
            )
            idx = np.flatnonzero((x > 0.68) & (x < 0.998) & (upper > 0.9))
            if not len(idx):
                continue
            chance = 0.1 + 0.9 * np.exp(-(((x.flat[idx] - 0.9) / 0.060) ** 2))
            if len(x) == 16:
                chance *= 0.85
            if dose != 32:
                chance *= 0.80
            idx = idx[rng.random(len(idx)) < chance]
            if len(idx) > 4096:
                idx = rng.choice(idx, size=4096, replace=False)
            if not len(idx):
                continue
            single = (y > 0.9) & (_neighbours(y > 0.9) == 0)
            adjacent = _neighbours(single) > 0
            for ix, centre, faces in _features(
                source, c, x, upper, before, after, mass, geom["redshift"], idx
            ):
                labels = np.column_stack(
                    (
                        y.flat[ix],
                        x.flat[ix],
                        np.full(len(ix), dose),
                        np.full(len(ix), len(c)),
                        np.full(len(ix), mass),
                        single.flat[ix],
                        adjacent.flat[ix],
                    )
                ).astype(np.float32)
                yield centre, faces, labels


def _train(
    centre,
    faces,
    labels,
    isolation,
    epochs,
    *,
    seed,
    relative,
    cost,
    isolated,
    adjacent,
    distance=0.0,
):
    """Combine soft threshold cross-entropy and a robust neutral-fraction error."""
    rng = np.random.default_rng(seed)
    params = _parameters(rng, faces.shape[-1], centre.shape[-1])
    y, x, dose, dim, mass, single, neighbours = labels.T
    scale = _temperature(mass, dim).astype(np.float32)
    margin = (x - 0.9) / scale
    truth = expit((y - 0.9) / (0.25 * scale))
    target = (y - x) / scale
    weight = (
        (0.5 + 0.5 * (dose / 32) ** 2)
        * (0.55 + 0.45 * (dim < 16))
        * (1 + 0.5 * isolation)
    )
    weight = (weight / weight.mean()).astype(np.float32)
    occupancy = 1 + single * isolated + neighbours * adjacent
    amplitude = 1 + distance * single + distance * neighbours
    means, seconds = ([np.zeros_like(v) for v in params] for _ in range(2))
    step = 0
    for epoch in range(epochs):
        order = rng.permutation(len(x))
        for start in range(0, len(x), 1024):
            ix = order[start : start + 1024]
            out, state = _forward(params, centre[ix], faces[ix], training=True)
            probability = expit(margin[ix] + out)
            residual = out - target[ix]
            threshold = (probability - truth[ix]) * occupancy[ix]
            threshold += cost * isolation[ix] * (1 - truth[ix]) * probability
            gradient = (
                weight[ix]
                * (
                    threshold
                    + relative * residual / np.hypot(1.0, residual) * amplitude[ix]
                )
                / len(ix)
            )
            gradients = _backward(params, state, gradient)
            step += 1
            phase = (epoch + start / len(x)) / epochs
            rate = 0.003 * (0.15 + 0.85 * (0.5 + 0.5 * np.cos(np.pi * phase)))
            for p, mean, second, g in zip(
                params, means, seconds, gradients, strict=True
            ):
                g += 0.0005 * p
                mean *= 0.9
                mean += 0.1 * g
                second *= 0.999
                second += 0.001 * g * g
                p -= (
                    rate
                    * (mean / (1 - 0.9**step))
                    / (np.sqrt(second / (1 - 0.999**step)) + 1e-7)
                )
    if not all(np.isfinite(w).all() for w in params):
        raise FloatingPointError("Nonfinite competition parameters")
    return [w.tolist() for w in params]


def fit(model, training_groups, *, training_seeds, epochs=12):
    """Fit three complementary face encoders on a frozen response checkpoint.

    Each group is an iterable of native training trajectories, in fixed input
    order. The sampler restarts with the same random state for each group.
    Keep the checkpoint and the ordering of training groups fixed to reproduce
    a specific fit. The target at a dose affects labels and loss weights only.
    """
    decoder._verify(model)
    head = model.get("geometry", {})
    if (
        len(head.get("fields", ())) != 2
        or "response_inventory" not in head
        or "aperture" not in head
        or any(
            k in head
            for k in (
                "shadow",
                "competition_front",
                "concentration",
                "graph",
                "competition_spectra",
            )
        )
    ):
        raise ValueError("Expected a two-field response checkpoint with an aperture")
    if type(epochs) is not int or epochs < 1:
        raise ValueError("Expected a positive number of competition epochs")
    allowed = set(map(int, training_seeds))
    if allowed.intersection(model.get("spectral_training_seeds", ())):
        raise ValueError("Competition training overlaps calibration seeds")
    used = set()
    parts = [
        item
        for records in training_groups
        for item in _examples(model, records, allowed, used)
    ]
    if not parts:
        raise ValueError("No trainable neutral fronts")
    centre, faces, labels = (np.concatenate(a) for a in zip(*parts, strict=True))
    del parts
    mu, su = centre.mean(axis=0), np.maximum(0.015, centre.std(axis=0))
    mv, sv = faces.mean(axis=(0, 1)), np.maximum(0.015, faces.std(axis=(0, 1)))
    isolation = centre[:, -1]
    centre = np.clip((centre - mu) / su, -5, 5)
    faces = np.clip((faces - mv) / sv, -5, 5)
    settings = (
        {
            "seed": 502,
            "relative": 3.0,
            "cost": 3.0,
            "isolated": 1.0,
            "adjacent": 2.0,
            "distance": 0.15,
        },
        {"seed": 401, "relative": 2.0, "cost": 0.5, "isolated": 0.0, "adjacent": 0.0},
        {"seed": 401, "relative": 2.0, "cost": 4.0, "isolated": 2.0, "adjacent": 3.0},
    )
    return {
        "schema": SCHEMA,
        "training_seeds": sorted(used),
        "parent_sha256": model["sha256"],
        "epochs": epochs,
        "mu": mu.tolist(),
        "su": su.tolist(),
        "mv": mv.tolist(),
        "sv": sv.tolist(),
        "weights": [
            _train(centre, faces, labels, isolation, epochs, **config)
            for config in settings
        ],
    }
