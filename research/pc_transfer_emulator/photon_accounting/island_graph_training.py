"""CPU training of a cubic graph on native coevals. No ML runtime is needed on Gadi."""

import numpy as np
from scipy.special import expit

from . import island_aperture as aperture
from . import island_aperture_training as loss
from . import island_cubic_graph as graph
from . import island_geometry_model as geometry
from . import island_learned_inventory as inventory


def examples(control, rows):
    """Keep the target field out of every feature, including the proposal's mass."""
    head = control["geometry"]["response_inventory"]
    for row in rows:
        s, c = inventory._fields(row["s"], row["c"])
        geom = {k: row[k] for k in ("redshift", "box_len", "periods")}
        xx, yy, _ = inventory.curve(head, s, c, **geom)
        for k, y in zip(row["stages"], row["xhi_stages"], strict=True):
            if not k:
                continue
            source = s * (int(k) / 32)
            energy = float(source.sum(dtype=np.longdouble) / c.sum(dtype=np.longdouble))
            m, _ = inventory._mass_at(head, source, c, xx, yy, energy, **geom)
            if not 0.0001 < m < 0.9999:
                continue
            raw, u, pieces, channels = geometry._components(
                control, source, c, m, **geom
            )
            x = geometry._front(control, raw, u, pieces, channels, c, m)
            if "aperture" in control["geometry"]:
                x = aperture.apply(
                    control["geometry"]["aperture"],
                    source,
                    c,
                    x,
                    u,
                    m,
                    *pieces,
                    redshift=geom["redshift"],
                )
            d = c / c.mean()
            f, odds = graph.inputs(
                d, source / c.mean(), u, x, *pieces, geom["redshift"]
            )
            yield {
                "f": f,
                "l": odds,
                "rho": d,
                "x": x,
                "u": u,
                "y": y,
                "k": int(k),
                "seed": int(row["seed"]),
                "arm": row["arm"],
            }


def initial(kind, depth, rng, *, width=24, edge=8):
    """Start near a zero log-odds correction."""
    if kind not in graph.KINDS or not 1 <= depth <= 8:
        raise ValueError("Invalid graph architecture")
    sizes = [(24, width)]
    for k in range(depth):
        extra = 0 if k == 0 else graph.KINDS.index(kind) * edge
        sizes.extend(
            (
                (width + extra, edge),
                (width + (3 if kind == "axial" else 2) * edge, width),
            )
        )
    sizes.extend(((width, 24), (24, 1)))
    weights = []
    for ni, no in sizes:
        scale = (0.03 if no == 1 else 0.85) / np.sqrt(ni)
        weights.extend(
            [(rng.normal(size=(ni, no)) * scale).astype("f"), np.zeros(no, "f")]
        )
    return weights


def _backward(f, idx, w, kind, cache, dscore):
    """VJP through the opposite-face gathers and both directional moments."""
    saved, h, a, hidden = cache
    grads = [None] * len(w)

    def linear(i, inputs, d):
        g = d.reshape(-1, d.shape[-1])
        grads[i] = inputs.reshape(-1, inputs.shape[-1]).T @ g
        grads[i + 1] = g.sum(0)
        return d @ w[i].T

    ds = dscore.reshape(-1, 1).astype(f.dtype)
    dhidden = linear(-2, hidden, ds)
    sig = expit(a)
    dh = linear(-4, h, dhidden * sig * (1 + a * (1 - sig)))
    upstream = 0
    opposite = np.arange(6) ^ 1
    for k in reversed(range(len(saved) - 1)):
        i = 2 + 4 * k
        e, m, pool, v, delta = saved[k + 1]
        dv = linear(i + 2, v, dh * (1 - delta * delta))
        width = dh.shape[1]
        dh = dh + dv[:, :width]
        dp, dvar, *axial = np.split(dv[:, width:], 3 if kind == "axial" else 2, axis=-1)
        dm = upstream + dp / 6 + (m - pool) * dvar / 3
        if axial:
            dm += (m[opposite] - pool) * axial[0] / 3
        grad = graph._move(dm * (1 - m * m), idx[opposite])
        if e.ndim == 2:
            dh += linear(i, e, grad.sum(0))
            upstream = 0
        else:
            de = linear(i, e, grad)
            dh += de[:, :, :width].sum(0)
            upstream = de[:, :, width : width + m.shape[-1]]
            if axial:
                upstream = upstream + de[opposite, :, width + m.shape[-1] :]
    linear(0, f, dh * (1 - saved[0] * saved[0]))
    return grads


def _crop(row, depth, side, rng):
    """Include the complete receptive field around each scored central cell."""
    n = len(row["x"])
    if n <= side + 2 * depth:
        return (
            row["f"],
            graph.neighbours(n),
            slice(None),
            tuple(row[k].ravel() for k in ("l", "u", "rho", "y")),
        )
    span = np.arange(-depth, side + depth)
    axes = [(i + span) % n for i in rng.integers(n, size=3)]
    coords = np.ix_(*axes)
    ids = (coords[0] * n + coords[1]) * n + coords[2]
    core = (slice(depth, depth + side),) * 3
    inside = np.arange(ids.size).reshape(ids.shape)[core].ravel()
    values = tuple(row[k].ravel()[ids[core].ravel()] for k in ("l", "u", "rho", "y"))
    return row["f"][ids.ravel()], graph.neighbours(len(span)), inside, values


def _crop_topology(x, y, positive):
    """VJP of singleton and edge cross-entropies on real crop neighbours only.

    The gradient includes all internal faces and only fully observed stars.
    The 0.020 temperature is absorbed into the loss weight, as for whole cubes.
    """
    n = round(x.size ** (1 / 3))
    if n**3 != x.size or n < 3:
        raise ValueError("Expected a cubic patch with an interior")
    idx = graph.neighbours(n)
    p = expit((x.ravel() - 0.9) / 0.020)
    t = expit((y.ravel() - 0.9) / 0.004)
    singleton = p * np.prod(1 - p[idx], axis=0)
    target = t * np.prod(1 - t[idx], axis=0)
    d = (1 - target) * singleton / (1 - singleton) - positive * target
    # Boundary centres lack at least one real neighbour. Their derivative
    # as neighbours of interior stars is still present.
    interior = np.zeros((n,) * 3, bool)
    interior[1:-1, 1:-1, 1:-1] = True
    d[~interior.ravel()] = 0
    grad = ((1 - p) * d - p * d[idx].sum(axis=0)).reshape(interior.shape)
    p, t = p.reshape(interior.shape), t.reshape(interior.shape)
    for axis in range(3):
        left = (slice(None),) * axis + (slice(None, -1),)
        right = (slice(None),) * axis + (slice(1, None),)
        prob = p[left] * p[right]
        slope = (prob - t[left] * t[right]) / (1 - prob) / 3
        grad[left] += (1 - p[left]) * slope
        grad[right] += (1 - p[right]) * slope
    return grad.reshape(x.shape)


def fit_member(rows, *, kind, depth=3, steps=3000, seed=6840, side=8, trial=None):
    """Adam fit on random periodic patches. No Fourier loss on cropped samples."""
    if not rows or steps <= 0 or side < 2:
        raise ValueError("Invalid graph training schedule")
    rng = np.random.default_rng(seed)
    width, lr, schedule = 24, 0.0025, "cosine"
    if trial is not None:
        from .island_graph_search import _gradient

        # Crops have complete convolution halos but are not periodic boxes.
        # Neither a wrapped topology loss nor a spectrum on them is physical.
        if (
            (trial.kind, trial.depth, trial.seed) != (kind, depth, seed)
            or trial.warm
            or trial.spectrum
            or (trial.topology and side < 3)
            or trial.schedule not in ("cosine", "linear")
            or not 0 < trial.lr < 1
            or trial.huber <= 0
            or trial.width < 1
            or trial.terminal < 1
        ):
            raise ValueError("Invalid cropped graph recipe")
        width, lr, schedule = trial.width, trial.lr, trial.schedule
        rows = [r for r in rows for _ in range(trial.terminal if r["k"] == 32 else 1)]
    w = initial(kind, depth, rng, width=width)
    m = [np.zeros_like(a) for a in w]
    v = [np.zeros_like(a) for a in w]
    for i in range(1, steps + 1):
        if (i - 1) % len(rows) == 0:
            order = rng.permutation(len(rows))
        example = rows[order[(i - 1) % len(rows)]]
        f, idx, core, (odds, u, c, y) = _crop(example, depth, side, rng)
        pred, cache = graph._run(f, idx, w, kind, training=True)
        dy = np.zeros_like(pred)
        if trial is None:
            dy[core] = loss._loss_gradient(odds + pred[core], u, c, y, 0, False)
        else:
            dy[core] = _gradient(
                odds + pred[core], u, c, y, trial, topology_fn=_crop_topology
            )
        grads = _backward(f, idx, w, kind, cache, dy)
        decay = (
            1 - i / steps
            if schedule == "linear"
            else (1 + np.cos(np.pi * i / steps)) / 2
        )
        rate = lr * (0.08 + 0.92 * decay)
        for a, p, q, g in zip(w, m, v, grads, strict=True):
            p *= 0.9
            p += 0.1 * g
            q *= 0.999
            q += 0.001 * g * g
            a -= rate * (p / (1 - 0.9**i)) / (np.sqrt(q / (1 - 0.999**i)) + 1e-7)
    result = {
        "kind": kind,
        "weights": [a.tolist() for a in w],
        "steps": steps,
        "seed": seed,
    }
    graph.parameters(result)
    return result
