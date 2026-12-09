"""Periodic multiscale neutral-field emulator with a learned local readout."""

import warnings
from itertools import product
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import logit

from research.pc_analytic_emulator.late_candidate import local_bound

from .island_front_model import _capped_odds


def _fields(source, capacity, z, box, periods):
    s, c = (np.asarray(a, dtype=np.float64) for a in (source, capacity))
    if (
        s.ndim != 3
        or s.shape != c.shape
        or len(set(s.shape)) != 1
        or len(s) < 2
        or not np.isfinite(s).all()
        or not np.isfinite(c).all()
        or np.any(c <= 0)
        or np.any(s < 0)
        or not np.isfinite([z, box]).all()
        or z < 0
        or box <= 0
        or not isinstance(periods, (int, np.integer))
        or isinstance(periods, (bool, np.bool_))
        or not 1 <= periods <= 24
    ):
        raise ValueError(
            "Expected finite native source and capacity on a periodic cube"
        )
    return s, c


def _channels(s, c, z, box, periods):
    """Construct finite-depth isotropic receptive fields on native inputs."""
    upper = local_bound(s, c, z, box)
    s, c = s / c.mean(), c / c.mean()
    remaining = c * upper
    extra = np.maximum(s - c + remaining, 0.0)
    eta = float(s.sum() / c.sum())
    cols = []

    def append(a):
        cols.append(np.broadcast_to(np.asarray(a, dtype=np.float32), c.shape))

    append(upper)
    append(np.log(c))
    append(np.log1p(s / c))
    append(eta)
    append(np.log1p((1 + z) ** 2 * box / len(c)))
    append(np.log(periods) / 3)
    # Source crowding and gradients distinguish an illuminated edge from an
    # isolated neutral cell at the same local source-to-atom ratio.
    for width in (0.65, 1.15, 2.1, 3.8, 6.0):
        sc = gaussian_filter(s, width, mode="wrap")
        cc = gaussian_filter(c, width, mode="wrap")
        q = sc / cc
        append(np.log1p(q))
        append(np.log(cc))
        append(np.log1p(gaussian_filter(s * s, width, mode="wrap") / (cc * cc)))
        grad2 = np.zeros_like(c)
        lap = np.zeros_like(c)
        for ax in range(3):
            plus, minus = np.roll(q, 1, ax), np.roll(q, -1, ax)
            grad2 += (plus - minus) ** 2
            lap += plus + minus - 2 * q
        append(np.log1p(grad2 * width**2))
        append(np.arcsinh(lap * width**2))
    broad = []
    # Each scale supplies an explicitly normalized estimate of nearby excess.
    # The learned readout combines every intermediate neighbourhood; this is
    # a fixed feed-forward feature map, with no paths or convergence loop.
    for width in (0.72, 1.15, 1.9, 3.1, 5.0):
        neighbours = gaussian_filter(remaining, width, mode="wrap")
        offers = np.divide(extra, np.maximum(neighbours, 1e-10))
        offers = np.minimum(offers, 1e8)
        fraction = gaussian_filter(offers, width, mode="wrap")
        accepted = np.minimum(fraction, 1.0)
        alloc = remaining * accepted
        share = remaining / np.maximum(fraction, 1.0)
        used = gaussian_filter(share, width, mode="wrap") / np.maximum(
            neighbours, 1e-10
        )
        extra *= np.clip(1.0 - used, 0.0, 1.0)
        remaining = np.maximum(0.0, remaining - alloc)
        broad.append(remaining / c)
        append(remaining / c)
        append(np.log1p(fraction))
        append(np.log1p(gaussian_filter(extra, width, mode="wrap") / c))
        append(gaussian_filter(remaining / c, width, mode="wrap"))
    # Pool oriented receptive fields over the cubic symmetry group. The
    # signals are computed at fixed offsets, independently of the number of
    # emitted photons and of the nominal path length.
    src_ratio = s / c
    diffuse = gaussian_filter(src_ratio, 0.85, mode="wrap")
    neutral = 0.5 * (broad[1] + broad[-1])
    for radius in (1, 2, 3):
        shell_size = 0
        summary = np.zeros((10, *s.shape), dtype=np.float32)
        maximum = np.zeros((5, *s.shape), dtype=np.float32)
        for offset in product((-1, 0, 1), repeat=3):
            length = sum(d * d for d in offset)
            if length != radius:
                continue
            shell_size += 1

            def nearby(a, n, offset=offset):
                return np.roll(a, tuple(n * d for d in offset), axis=(0, 1, 2))

            near = nearby(neutral, 1)
            local = np.log1p(nearby(src_ratio, 1))
            deep = np.log1p(nearby(diffuse, 2))
            far = np.log1p(nearby(diffuse, 4))
            face = nearby(broad[1], 2)
            shield = np.exp(-near * (1.0 + nearby(c, 1)))
            incoming = deep * shield
            signals = (
                local,
                deep,
                far,
                incoming,
                near,
                local * near,
                far * near,
                deep * face,
                face,
                far * face,
            )
            for i, signal in enumerate(signals):
                summary[i] += signal
                if i < 5:
                    np.maximum(maximum[i], signal, out=maximum[i])
        for row in summary:
            append(row / shell_size)
        for row in maximum:
            append(row)
    return cols, upper


def _rows(cols, indices):
    return np.column_stack([a.flat[indices] for a in cols])


def _fit_base(samples, training_seeds, epochs):
    """Fit to (seed,source,capacity,xHI,z,box length,path periods) training records."""
    permitted = set(map(int, training_seeds))
    rng = np.random.default_rng(27042027)
    xx, yy = [], []
    used = set()
    for seed, source, capacity, neutral, z, box, periods in samples:
        if seed not in permitted:
            raise ValueError(f"Seed {seed} is outside the training set")
        s, c = _fields(source, capacity, z, box, periods)
        ref = np.asarray(neutral, dtype=np.float64)
        if (
            ref.shape != c.shape
            or not np.isfinite(ref).all()
            or np.any((ref < -1e-9) | (ref > 1 + 1e-9))
        ):
            raise ValueError("Invalid training neutral field")
        used.add(int(seed))
        cols, upper = _channels(s, c, z, box, periods)
        eligible = np.flatnonzero(upper.ravel() > 1e-4)
        if not eligible.size:
            continue
        take = rng.choice(eligible, min(4096, len(eligible)), replace=False)
        fraction = np.clip(ref.ravel()[take] / upper.ravel()[take], 0.0, 1.0)
        xx.append(_rows(cols, take))
        yy.append((2 / np.pi * np.arcsin(np.sqrt(fraction))).astype(np.float32))
    if not xx:
        raise ValueError("No eligible cells in training fields")
    x, y = np.concatenate(xx), np.concatenate(yy)
    spec = _train_net(x, y, (64, 48), epochs, seed=712)
    return {"schema": "local-periodic-field-v2", "seed_ids": sorted(used), "base": spec}


def _train_net(x, y, widths, epochs, *, seed):
    from sklearn.exceptions import ConvergenceWarning
    from sklearn.neural_network import MLPRegressor
    from threadpoolctl import threadpool_limits

    center = np.mean(x, axis=0, dtype=np.float64)
    scale = np.maximum(np.std(x, axis=0, dtype=np.float64), 0.03)
    x = np.clip((x - center.astype(np.float32)) / scale.astype(np.float32), -12, 12)
    net = MLPRegressor(
        hidden_layer_sizes=widths,
        max_iter=epochs,
        learning_rate_init=0.0013,
        batch_size=min(512, len(x)),
        random_state=seed,
        tol=0,
        n_iter_no_change=epochs + 1,
    )
    # The number of updates is fixed before validation.
    with threadpool_limits(limits=1, user_api="blas"), warnings.catch_warnings():
        warnings.simplefilter("ignore", ConvergenceWarning)
        net.fit(x, y)
    return {
        "center": center.tolist(),
        "scale": scale.tolist(),
        "weights": [v.tolist() for v in net.coefs_],
        "biases": [v.tolist() for v in net.intercepts_],
    }


def _forward_cols(net, cols, shape):
    weights = [np.asarray(v, dtype=np.float32) for v in net["weights"]]
    biases = [np.asarray(v, dtype=np.float32) for v in net["biases"]]
    center, scale = (np.asarray(net[k], dtype=np.float32) for k in ("center", "scale"))
    scores = np.empty(np.prod(shape), dtype=np.float64)
    for first in range(0, len(scores), 32768):
        region = slice(first, min(first + 32768, len(scores)))
        hidden = np.clip((_rows(cols, region) - center) / scale, -12, 12)
        for w, b in zip(weights[:-1], biases[:-1], strict=True):
            hidden = np.maximum(hidden @ w + b, 0.0)
        scores[region] = (hidden @ weights[-1] + biases[-1]).ravel()
    return scores.reshape(shape)


def _base_angles(model, s, c, z, box, periods):
    cols, upper = _channels(s, c, z, box, periods)
    return np.pi / 2 * np.clip(
        _forward_cols(model["base"], cols, c.shape), 1e-5, 1 - 1e-5
    ), upper


def _project(angles, upper, c, target):
    return _capped_odds(
        logit(np.sin(np.clip(angles, 1e-5, np.pi / 2 - 1e-5)) ** 2), upper, c, target
    )


def _angles(x, upper):
    return np.arcsin(np.sqrt(np.clip(x / np.maximum(upper, 1e-12), 0, 1)))


def _second_channels(s, c, field):
    """Pool oriented patches of the first prediction over the cubic symmetry group."""
    mean = c.mean()
    capacity = c / mean
    source = s / mean
    excess = np.maximum(source - capacity, 0)
    cols = [field, capacity, np.log1p(source), field * capacity]
    phases = np.stack(
        [
            np.sqrt(field),
            field,
            field * field,
            np.maximum(field - 0.9, 0),
            np.maximum(0.1 - field, 0),
        ]
    )
    for width in (0.65, 1.15, 2.2, 4.0):
        cols.extend(
            gaussian_filter(phases, sigma=(0, width, width, width), mode="wrap")
        )

    for offset_group in (1, 2, 3):
        totals = np.zeros((12, *field.shape), dtype=np.float32)
        maxima = np.full_like(totals, -np.inf)
        minima = np.full_like(totals, np.inf)
        count = 0
        for direction in product((-1, 0, 1), repeat=3):
            if sum(component**2 for component in direction) != offset_group:
                continue
            count += 1

            def nearby(arr, step, direction=direction):
                return np.roll(arr, tuple(step * d for d in direction), axis=(0, 1, 2))

            adjacent_neutral = nearby(field, 1)
            adjacent_ionized = 1 - adjacent_neutral
            outer_ionized = 1 - nearby(field, 2)
            adjacent_excess = np.log1p(nearby(excess, 1))
            outer_excess = np.log1p(nearby(excess, 2))
            opposite_neutral = nearby(field, -1)
            signals = (
                adjacent_ionized,
                outer_ionized,
                adjacent_excess,
                outer_excess * adjacent_ionized,
                adjacent_ionized * outer_ionized,
                adjacent_ionized * (1 - nearby(field, 3)),
                adjacent_excess * opposite_neutral,
                adjacent_neutral * outer_ionized,
                np.log1p(nearby(excess, 3))
                * (adjacent_ionized * 0.5 + outer_ionized * 0.5),
                adjacent_neutral * opposite_neutral,
                nearby(capacity, 1) * adjacent_neutral,
                np.log1p(nearby(source, 2) + nearby(source, 1)),
            )
            for i, signal in enumerate(signals):
                totals[i] += signal
                np.maximum(maxima[i], signal, out=maxima[i])
                np.minimum(minima[i], signal, out=minima[i])
        cols.extend(totals / count)
        cols.extend(maxima)
        cols.extend(minima)
    return [np.asarray(v, dtype=np.float32) for v in cols]


def fit(samples, *, training_seeds, epochs=55):
    """Fit two native-input readouts on authorized training realizations.

    Separate seeds fit the second stage when at least eight are available.
    Calibration examples are streamed through disk so the training iterator
    may supply large cosmological volumes one at a time.
    """
    if not isinstance(epochs, int) or epochs < 1:
        raise ValueError("Expected a positive epoch count")
    seeds = sorted({int(s) for s in training_seeds})
    separated = len(seeds) >= 8
    rng = np.random.default_rng(110329)
    secondary = set(rng.permutation(seeds)[::3]) if separated else set(seeds)
    with TemporaryDirectory(prefix="pc_local_emulator_") as temp:
        cases = []

        def first_stage():
            for i, record in enumerate(samples):
                seed, s, c, ref, z, box, periods = record
                if seed not in seeds:
                    raise ValueError(f"Seed {seed} is outside the training set")
                if seed in secondary:
                    path = Path(temp) / f"{i}.npz"
                    np.savez(path, s=s, c=c, ref=ref)
                    cases.append((path, int(seed), z, box, periods))
                if not separated or seed not in secondary:
                    yield record

        model = _fit_base(first_stage(), seeds, epochs)
        features, targets = [], []
        for path, _seed, z, box, periods in cases:
            with np.load(path, allow_pickle=False) as data:
                s, c = _fields(data["s"], data["c"], z, box, periods)
                ref = np.asarray(data["ref"], dtype=np.float64)
            if (
                ref.shape != s.shape
                or not np.isfinite(ref).all()
                or np.any((ref < -1e-9) | (ref > 1 + 1e-9))
            ):
                raise ValueError("Invalid training neutral field")
            target = float(np.average(ref, weights=c))
            if target < 1e-7 or target > 1 - 1e-7:
                continue
            base, upper = _base_angles(model, s, c, z, box, periods)
            x = _project(base, upper, c, target)
            eligible = np.flatnonzero(upper.ravel() > 1e-5)
            if not eligible.size:
                continue
            take = rng.choice(eligible, min(2304, len(eligible)), replace=False)
            features.append(_rows(_second_channels(s, c, x), take))
            targets.append(
                (_angles(ref, upper) - _angles(x, upper))
                .ravel()[take]
                .astype(np.float32)
            )
        if features:
            model["residual"] = _train_net(
                np.concatenate(features),
                np.concatenate(targets),
                (80, 48),
                min(epochs, 45),
                seed=341,
            )
        model["seed_ids"] = sorted(set(model["seed_ids"]) | {r[1] for r in cases})
        return model


def predict(model, source, capacity, *, redshift, box_len, periods=8, target_mass):
    """Infer continuous xHI from native fields and an independently predicted global mass."""
    if model.get("schema") != "local-periodic-field-v2":
        raise ValueError("Unknown local field emulator")
    s, c = _fields(source, capacity, redshift, box_len, periods)
    target_mass = float(target_mass)
    if not np.isfinite(target_mass) or not 0 <= target_mass <= 1:
        raise ValueError("Neutral mass must be a fraction in [0,1]")
    if not s.any():
        if target_mass != 1.0:
            raise ValueError("A source-free field requires unit neutral mass")
        return np.ones_like(c)
    if target_mass == 0:
        return np.zeros_like(c)
    upper = local_bound(s, c, redshift, box_len)
    ceiling = float(np.average(upper, weights=c))
    if target_mass > ceiling + 2e-13:
        raise ValueError("Requested neutral mass exceeds local hydrogen bounds")
    if target_mass >= ceiling:
        return upper
    base, upper = _base_angles(model, s, c, redshift, box_len, periods)
    field = _project(base, upper, c, target_mass)
    if "residual" not in model:
        return field
    delta = _forward_cols(model["residual"], _second_channels(s, c, field), c.shape)
    return _project(_angles(field, upper) + delta, upper, c, target_mass)
