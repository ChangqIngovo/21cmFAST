"""Local uncertainty and two-hop isolation in the periodic neutral field.

Fit the conditional displacement and width of the graph residual on a
separate calibration sample. At prediction time the six faces and their
remaining neighbours estimate the cost of creating an isolated cell or
attaching a weak cell to an otherwise isolated neighbour. The correction
precedes dose ordering, so it cannot look at other query amplitudes.
"""

import numpy as np
from scipy.optimize import minimize
from scipy.special import expit

from . import island_competition_front as front
from . import island_cubic_graph as graph
from . import island_front_risk
from . import island_latent_trajectory as decoder

SCHEMA = "neutral-local-topology-v1"
_WIDTH = 58
_CHUNK = 32768
# Ridge, classification weight, displacement gain, isolation cost,
# attachment cost, and mixing fraction of the guarded competition field.
_RECIPES = {
    "balanced": (0.005, 2.0, 1.0, 0.10, 0.35, 0.20),
    "recall": (0.010, 10.0, 1.5, 0.10, 0.25, 0.10),
}


def guarded(base, raw, upper, c, mass):
    """Reproduce the earlier boundary guard while retaining the graph field."""
    if not 1e-5 < mass < 0.9999:
        return raw
    mid = 0.5 * (raw + base)
    isolated = island_front_risk._support(mid)[0]
    near = np.exp(-(((mid - 0.9) / 0.05) ** 2))
    return decoder._project(
        base + 0.5 * near * (raw - base) - 0.004 * near * isolated, upper, c, mass
    )


def _features(s, c, x, upper, mass, before, after):
    """Invariant centre and face summaries for plausible threshold crossings."""
    candidates = np.flatnonzero((abs(x - 0.9) < 0.11) & (upper > 0.9))
    if not len(candidates):
        return
    neighbours = graph.neighbours(len(x))
    p = s / c.mean()
    d = c / c.mean()
    for start in range(0, len(candidates), _CHUNK):
        ix = candidates[start : start + _CHUNK]
        indices = neighbours[:, ix]
        z = x.flat[indices]
        top = np.sort(z, axis=0)[::-1]
        e = np.clip(x.flat[ix] - before.flat[ix], -0.19, 0.19)
        f = np.clip(x.flat[ix] - after.flat[ix], -0.19, 0.19)
        gap = np.maximum(0, upper.flat[ix] - x.flat[ix])
        a, b = before.flat[indices], after.flat[indices]
        density, source, limit = d.flat[indices], p.flat[indices], upper.flat[indices]
        clear = np.exp(-4 * z * density)
        donor = np.maximum(source - density * (1 - limit), 0)
        pair = z[::2] * z[1::2]
        ratio = s.flat[ix] / c.flat[ix]
        delta = x.flat[ix] - 0.9

        def stats(y):
            return y.mean(0), y.std(0)

        def transform(y):
            return np.arcsinh(y / 0.025)

        data = (
            delta,
            mass,
            mass**2,
            np.log(mass + 0.01),
            np.log(d.flat[ix]),
            np.log(ratio + 0.005),
            np.sqrt(gap),
            np.log(gap + 0.002),
            transform(e),
            transform(f),
            transform(abs(e)),
            transform(abs(f)),
            transform(abs(e - f)),
            *stats(z),
            *stats(np.log(density)),
            *stats(np.log1p(source)),
            *stats((limit - z) * density),
            top[0],
            top[1],
            top[2],
            top[-1],
            *stats(abs(a - b)),
            *stats(a - z),
            *stats(b - z),
            *stats(pair),
            pair.max(0),
            pair.min(0),
            *stats(clear),
            *stats(donor),
            *stats(donor * clear),
            *stats(limit),
            *stats(np.minimum(z, limit - z)),
            *stats(np.log(z + 0.01)),
            e,
            f,
            e**2,
            f**2,
            ratio,
            upper.flat[ix],
            d.flat[ix] * gap,
            delta**2,
            abs(delta),
            np.std(a - b, axis=0),
            np.mean((a - b) * z, axis=0),
        )
        yield ix, np.stack([np.broadcast_to(q, len(ix)) for q in data], axis=1)


def _costs(centre, scale):
    """Compute isolation and the risk of attaching to a singleton.

    Treat the soft occupancy of each cell as an independent Bernoulli
    approximation. For edge i -> j, leave i out of the product of empty
    neighbours around j. Products over edges are a local approximation
    because two neighbours can share second-hop cells.
    """
    p = expit((centre - 0.9) / (0.75 * scale)).ravel()
    nb = graph.neighbours(len(centre))
    empty = np.maximum(1 - p, 1e-10)
    isolated = np.ones_like(p)
    for face in nb:
        isolated *= empty[face]
    single = p * isolated
    none = np.ones_like(p)
    for face in nb:
        none *= 1 - np.clip(single[face] / empty, 0.0, 1.0)
    return isolated.reshape(centre.shape), (1 - none).reshape(centre.shape)


def _conserve(x, trial, upper, c, mass):
    """Preserve neutral mass and, when feasible, the original volume mean."""
    d = c / c.mean()
    trial = np.clip(trial, 0, upper)
    offset = trial - x
    slack = np.minimum(trial, upper - trial) * (
        -np.expm1(-(((trial - 0.9) / 0.03) ** 2))
    )
    wd = slack * d
    gram = np.array([[slack.sum(), wd.sum()], [wd.sum(), (wd * d).sum()]])
    # Use a relative rank test because late fields can have very little slack.
    if np.linalg.det(gram) > max(1e-18, 1e-10 * gram[0, 0] * gram[1, 1]):
        a, b = np.linalg.solve(gram, [offset.sum(), (offset * d).sum()])
        correction = a + b * d
        if np.max(abs(correction)) < 0.95:
            return trial - slack * correction
    if wd.sum() > 1e-12:
        correction = (offset * d).sum() / wd.sum()
        if abs(correction) < 0.95:
            return trial - slack * correction
    return decoder._project(trial, upper, c, mass)


def _parameters(head):
    if head.get("schema") != SCHEMA or head.get("recipe") not in _RECIPES:
        raise ValueError("Invalid topology checkpoint")
    values = tuple(
        np.asarray(head[k], dtype=float) for k in ("mean", "scale", "weights")
    )
    shapes = ((_WIDTH,), (_WIDTH,), (_WIDTH + 1, 2))
    if any(
        v.shape != shape or not np.isfinite(v).all()
        for v, shape in zip(values, shapes, strict=True)
    ) or np.any(values[1] <= 0):
        raise ValueError("Invalid topology parameters")
    return values


def apply(head, s, c, x, upper, mass, before, after, *, redshift, base):
    """Combine the competition field x and its unguarded graph prediction base."""
    mean, sd, weights = _parameters(head)
    if any(a.shape != c.shape for a in (s, x, upper, before, after, base)):
        raise ValueError("Topology inputs must share a grid")
    if not 0.01 <= mass < 1 or base.max() < 0.7:
        return x
    _, _, gain, isolation, attachment, mix = _RECIPES[head["recipe"]]
    scale = np.full_like(base, 0.015)
    shift = np.zeros_like(base)
    for idx, features in _features(s, c, base, upper, mass, before, after):
        standard = np.clip((features - mean) / sd, -4, 4)
        v, q = (standard @ weights[1:] + weights[0]).T
        width = 0.01 * np.exp(np.clip(q, -1.5, 1.6))
        scale.flat[idx] = width
        shift.flat[idx] = width * np.clip(v, -1.25, 1.25)
    single, adjacent = _costs(base + 0.5 * shift, scale)
    taper = np.exp(-(((base - 0.9) / 0.055) ** 2))
    delta = gain * shift - scale * (isolation * single + attachment * adjacent)
    trial = (1 - mix) * base + mix * x + taper * delta
    field = _conserve(x, trial, upper, c, mass)
    return _conserve(x, front.restore_power(x, field, upper, c), upper, c, mass)


def _fit(features, x, y, recipe):
    """Student-t location/scale likelihood and a strong-cell logistic loss."""
    ridge, classification = _RECIPES[recipe][:2]
    weight = 0.05 + np.exp(-(((x - 0.9) / 0.042) ** 2))
    mean = features.mean(axis=0)
    sd = np.maximum(1e-3, features.std(axis=0))
    design = np.column_stack([np.ones(len(x)), np.clip((features - mean) / sd, -4, 4)])
    residual = (y - x) / 0.01
    margin = (x - 0.9) / 0.01
    labels = (y > 0.9).astype(float)
    total = weight.sum()

    def loss(params):
        theta = params.reshape(-1, 2)
        location, log_scale = (design @ theta).T
        scale = np.exp(np.clip(log_scale, -20, 20))
        z = margin / scale + location
        r = residual / scale - location
        terms = (
            log_scale
            + 2 * np.log1p(r * r / 3)
            + classification * (np.logaddexp(0.0, z) - labels * z)
        )
        density = 4 * r / (3 + r * r)
        logistic = classification * (expit(z) - labels)
        d_location = logistic - density
        d_scale = 1 - (density * residual / scale + logistic * margin / scale) * (
            abs(log_scale) < 20
        )
        grad = design.T @ (
            np.column_stack([d_location, d_scale]) * (weight / total)[:, None]
        )
        grad[1:] += 2 * ridge * theta[1:]
        return np.sum(weight * terms) / total + ridge * (
            theta[1:] ** 2
        ).sum(), grad.ravel()

    result = minimize(
        loss,
        np.zeros(design.shape[1] * 2),
        jac=True,
        method="L-BFGS-B",
        options={"maxiter": 450},
    )
    if not result.success or not np.isfinite(result.x).all():
        raise FloatingPointError(
            f"Topology calibration failed to converge {result.message}"
        )
    return {
        "schema": SCHEMA,
        "recipe": recipe,
        "mean": mean.tolist(),
        "scale": sd.tolist(),
        "weights": result.x.reshape(-1, 2).tolist(),
        "samples": len(x),
    }


def _examples(parent, records, allowed, used):
    from . import island_aperture, island_geometry_model, island_learned_inventory

    head = parent["geometry"]
    network = dict(head["graph"], boundary_guard=False)
    inventory = head["response_inventory"]
    for row in records:
        seed = int(row["seed"])
        if seed not in allowed:
            raise ValueError("Unregistered topology training seed")
        used.add(seed)
        s, c = island_learned_inventory._fields(row["s"], row["c"])
        geom = {k: row[k] for k in ("redshift", "box_len", "periods")}
        xs, ys, _ = island_learned_inventory.curve(inventory, s, c, **geom)
        for dose, y in zip(row["stages"], row["xhi_stages"], strict=True):
            if dose not in (12, 16, 20, 24, 28, 30, 31, 32):
                continue
            if (
                y.shape != c.shape
                or not np.isfinite(y).all()
                or np.any((y < 0) | (y > 1))
            ):
                raise ValueError("Invalid topology labels")
            source = s * (int(dose) / 32)
            energy = float(source.sum(dtype=np.longdouble) / c.sum(dtype=np.longdouble))
            mass, _ = island_learned_inventory._mass_at(
                inventory, source, c, xs, ys, energy, **geom
            )
            if not 0.003 < mass < 0.97:
                continue
            raw, upper, pieces, native = island_geometry_model._components(
                parent, source, c, mass, **geom
            )
            raw = island_geometry_model._front(
                parent, raw, upper, pieces, native, c, mass
            )
            raw = island_aperture.apply(
                head["aperture"],
                source,
                c,
                raw,
                upper,
                mass,
                *pieces,
                redshift=geom["redshift"],
            )
            base = graph.apply(
                network, source, c, raw, upper, mass, *pieces, redshift=geom["redshift"]
            )
            for idx, feats in _features(source, c, base, upper, mass, *pieces):
                yield feats, base.flat[idx], y.flat[idx]


def _train(parent, records, training_seeds, recipes):
    decoder._verify(parent)
    allowed = set(map(int, training_seeds))
    head = parent["geometry"]
    held = set(parent.get("spectral_training_seeds", ()))
    for key in ("graph", "competition_front"):
        held.update(head[key]["training_seeds"])
    if held & allowed:
        raise ValueError(
            "Topology calibration overlaps graph, competition or reserved spectra"
        )
    used = set()
    parts = list(_examples(parent, records, allowed, used))
    if not parts or used != allowed:
        raise ValueError("Incomplete topology calibration sample")
    arrays = [np.concatenate(items) for items in zip(*parts, strict=True)]
    return {
        name: dict(
            _fit(*arrays, name),
            training_seeds=sorted(used),
            parent_sha256=parent["sha256"],
        )
        for name in recipes
    }


def fit(parent, records, *, training_seeds, recipe="balanced"):
    """Calibrate one recipe using the parent's own predicted hydrogen inventory."""
    if recipe not in _RECIPES:
        raise ValueError("Unknown topology recipe")
    return _train(parent, records, training_seeds, [recipe])[recipe]


def fit_both(parent, records, *, training_seeds):
    """Fit both fixed recipes with the same graph evaluations."""
    return _train(parent, records, training_seeds, _RECIPES)
