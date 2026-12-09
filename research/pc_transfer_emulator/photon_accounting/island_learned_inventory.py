"""Learn the scalar photon inventory directly from the native source and hydrogen grids."""

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.spatial.distance import cdist

from research.pc_analytic_emulator.late_candidate import local_bound

SCHEMA = "native-pooled-inventory-v1"
_BANDWIDTH = 1.5
FLOOR = 1e-12
_MAX_GRID = 32


def _fields(source, capacity):
    s, c = (np.asarray(a, dtype=np.float64) for a in (source, capacity))
    if (
        s.ndim != 3 or s.shape != c.shape or len(set(s.shape)) != 1
        or min(s.shape) < 2 or not np.isfinite(s).all() or not np.isfinite(c).all()
        or np.min(s) < 0 or np.min(c) <= 0
    ):
        raise ValueError("Expected finite nonnegative source and positive hydrogen on a cubic grid")
    return s, c


def _pool(v):
    # Retain every cell when dimensions cannot be evenly downsampled.
    block = (len(v) + _MAX_GRID - 1) // _MAX_GRID
    while len(v) % block:
        block += 1
    m = len(v) // block
    if m < 4 or block == 1:
        return v
    return v.reshape(m, block, m, block, m, block).mean(axis=(1, 3, 5))


def _stats(values):
    a = np.asarray(values).ravel()
    return [np.std(a), *np.quantile(a, [0.05, 0.2, 0.5, 0.8, 0.95, 0.99]), a.max()]


def _columns(source, capacity, box_len, redshift, periods):
    s, c = _fields(source, capacity)
    if (
        not np.isfinite([box_len, redshift, periods]).all()
        or box_len <= 0 or redshift < 0 or periods <= 0
    ):
        raise ValueError("Invalid coeval geometry")
    energy = float(s.sum(dtype=np.longdouble) / c.sum(dtype=np.longdouble))
    s = s / s.mean() if energy else np.zeros_like(s)
    c = c / c.mean()
    n = len(s)
    v = [np.log(n), np.log(box_len / n), np.log1p(redshift), np.log(periods)]
    for a in (np.log(c), np.log1p(s), np.log1p(s / c)):
        v.extend(_stats(a))
    v.extend([np.mean(s * c), np.mean(s * s), np.mean(c * c)])
    s, c = _pool(s), _pool(c)
    # Isotropic smoothers and periodically projected source/hydrogen contrasts
    # encode clustering in 3D and the amount of persistent overdensity along
    # each grid axis. There is no ray path, angular state, or dose evolution.
    for fraction in (0.035, 0.09, 0.18):
        smooth_s = gaussian_filter(s, max(0.5, fraction * len(s)), mode="wrap")
        smooth_c = gaussian_filter(c, max(0.5, fraction * len(s)), mode="wrap")
        d = np.log(np.maximum(smooth_s, 1e-12) / smooth_c)
        v.extend(_stats(d))
        v.append(np.mean(s * d))
        projections = [np.mean(d, axis=axis) for axis in range(3)]
        v.extend(np.mean([_stats(a) for a in projections], axis=0))
    projections = [np.log((np.mean(s, axis=ax) + 1e-10) / np.mean(c, axis=ax)) for ax in range(3)]
    v.extend(np.mean([_stats(a) for a in projections], axis=0))
    return np.asarray(v), energy


def _implied_width(energy, reserve):
    # Softplus interpolates between fully absorbed photons and global excess.
    # Its width controls leakage before E/H=1 and surviving neutral H afterwards.
    tail = max(FLOOR, reserve - max(energy - 1, 0.0))
    delta = abs(energy - 1)
    lo, hi = 0.0, max(2.0, 3 * tail)
    for _ in range(52):
        mid = (lo + hi) / 2
        trial = mid * np.logaddexp(0, -delta / mid)
        if trial < tail:
            lo = mid
        else:
            hi = mid
    return (lo + hi) / 2


def _train_design(shapes, energies, doses):
    # Larger groups (e.g. many quantiles of one feature) share their distance scale.
    head = np.column_stack((np.log(doses / 32), energies, np.maximum(energies - 1, 0)))
    return np.column_stack((shapes, head))


def _geometry_key(n, box_len, redshift, periods):
    return f"{n}/{float(box_len).hex()}/{float(redshift).hex()}/{float(periods).hex()}"


def _completion_limits(examples):
    # Only transfer a measured complete end of a trajectory within its own
    # geometry and epoch, backed by more than one independent training seed.
    limits = {}
    for key, rows in examples.items():
        seeds = {seed for seed, _, complete in rows if complete}
        if len(seeds) < 2:
            continue
        last_active = max((energy for _, energy, complete in rows if not complete), default=0.)
        above = [energy for _, energy, complete in rows if complete and energy > last_active]
        if above and all(any(a > last_active and ok and s == seed for s, a, ok in rows) for seed in seeds):
            limits[key] = max(min(a for s, a, ok in rows if s == seed and a > last_active and ok) for seed in seeds)
    return limits


def fit(samples, *, training_seeds):
    """Fit CPU-only kernel regression to independent training ledgers in per-H units.

    Each sample has seed, s, c, redshift, box_len, periods and unabsorbed_per_H.
    For a prefix, scale s to the cumulative emitted total and pass the number of
    completed doses. Every sample must belong to a declared training seed.
    """
    allowed = set(int(seed) for seed in training_seeds)
    features, energies, doses, targets, used = [], [], [], [], set()
    endpoints = {}
    for row in samples:
        seed = int(row["seed"])
        if seed not in allowed:
            raise ValueError("Inventory training sample outside training_seeds")
        shape, e = _columns(row["s"], row["c"], row["box_len"], row["redshift"], row["periods"])
        dose = int(row.get("doses", 32))
        y = float(row["unabsorbed_per_H"])
        if (not np.isfinite(y) or not max(0, e - 1) - 1e-8 <= y <= e + 1e-8 or dose < 1):
            raise ValueError("Training ledger is outside the physical photon inventory")
        if e == 0:
            continue
        if dose == 32 and "xhi" in row:
            true_field = np.asarray(row["xhi"])
            if true_field.shape != np.shape(row["c"]) or not np.isfinite(true_field).all():
                raise ValueError("Invalid field for training the complete-ionization endpoint")
            key = _geometry_key(len(row["c"]), row["box_len"], row["redshift"], row["periods"])
            complete = e >= 1 and np.max(true_field) <= 8 * np.finfo(np.float64).eps
            endpoints.setdefault(key, []).append((seed, e, bool(complete)))
        features.append(shape)
        energies.append(e)
        targets.append(np.log(_implied_width(e, y)))
        doses.append(dose)
        used.add(seed)
    if not targets:
        raise ValueError("Inventory fit requires positive-emission training rows")
    x = _train_design(features, np.asarray(energies), np.asarray(doses))
    # Share morphology across nearby energy and geometry while keeping a strong
    # distinction between path lengths and between spatial grid resolutions.
    mean, scale = x.mean(axis=0), x.std(axis=0)
    scale[scale < 1e-6] = 1.0
    weight = np.full(x.shape[1], 1 / np.sqrt(x.shape[1] - 7))
    weight[:4] = [1.1, 0.5, 0.25, 1.1]
    weight[-3:] = [0.15, 1., 0.5]
    scale /= weight
    norm = (x - mean) / scale
    response = np.asarray(targets)
    distances = cdist(norm, norm, metric="sqeuclidean")
    covariance = np.exp(-0.5 * distances / _BANDWIDTH**2)
    covariance.flat[::len(covariance) + 1] += 0.04
    intercept = float(np.median(response))
    weights = np.linalg.solve(covariance, response - intercept)
    return {
        "schema": SCHEMA, "training_seeds": sorted(used),
        "completed_energy_per_H": _completion_limits(endpoints),
        "mean": mean.tolist(), "scale": scale.tolist(), "centres": norm.tolist(),
        "weights": weights.tolist(), "intercept": intercept,
        "width_bounds": [float(min(response)), float(max(response))],
    }


def curve(model, source, capacity, *, redshift, box_len, periods=8):
    """Construct a monotone 1-Lipschitz reserve curve reusable for source rescalings."""
    if model.get("schema") != SCHEMA:
        raise ValueError("Incompatible learned inventory coefficients")
    shape, energy = _columns(source, capacity, box_len, redshift, periods)
    # Sampling width in absolute E/H makes predictions invariant to how many
    # source amplitudes a caller requests in one batch.
    key = _geometry_key(len(capacity), box_len, redshift, periods)
    limit = model["completed_energy_per_H"].get(key)
    grid = np.linspace(0, 2, 801)
    if limit is not None:
        grid = np.union1d(grid, [limit])
    design = _train_design(np.broadcast_to(shape, (len(grid), len(shape))), grid, np.full_like(grid, 32))
    norm = (design - model["mean"]) / model["scale"]
    centres = np.asarray(model["centres"])
    shape_distance = np.sum((norm[0, :-3] - centres[:, :-3]) ** 2, axis=1)
    energy_distance = cdist(norm[:, -3:], centres[:, -3:], metric="sqeuclidean")
    covariance = np.exp(-0.5 * (energy_distance + shape_distance) / _BANDWIDTH**2)
    log_width = np.clip(covariance @ model["weights"] + model["intercept"], *model["width_bounds"])
    width = np.exp(log_width)
    reserve = np.maximum(grid - 1, 0) + width * np.logaddexp(0., -abs(grid - 1) / width)
    if limit is not None:
        reserve = np.minimum(reserve, np.maximum(limit - 1., grid - 1.))
    reserve = np.maximum.accumulate(np.clip(reserve, 0, grid))
    absorb = np.maximum.accumulate(np.minimum(1.0, grid - reserve))
    return grid, grid - absorb, energy


def predict(model, source, capacity, *, redshift, box_len, periods=8):
    """Predict escaped plus pending photons per H from native inputs."""
    xs, ys, energy = curve(model, source, capacity, redshift=redshift, box_len=box_len, periods=periods)
    reserve = float(np.interp(energy, xs, ys) + max(0., energy - xs[-1]))
    if energy == 0.0:
        return 0.0
    limit = model["completed_energy_per_H"].get(_geometry_key(len(capacity), box_len, redshift, periods))
    if limit is not None and energy >= limit:
        return max(0.0, energy - 1.0)
    # The spatial head observes the same native one-cell absorption bound.
    # Its maximum remaining H implies an upper bound on the predicted reserve.
    s, c = _fields(source, capacity)
    upper = local_bound(s, c, redshift, box_len)
    neutral_max = np.sum(c * upper, dtype=np.longdouble) / c.sum(dtype=np.longdouble)
    floor = max(0.0, energy - 1.0)
    ceiling = max(floor, min(energy, float(energy - 1 + neutral_max)))
    return float(np.clip(reserve, floor, ceiling))
