"""Shared directional messages on the six faces of each periodic grid.

The pooled model keeps two moments of its incoming messages. The directed
version additionally passes the message arriving from the opposite side
into the next layer along the same axis. The axial version also models
backward messages and correlations between opposite faces. No extra
voxel labels, ray transport, seed or source-placement flag enter inference.
"""

from functools import lru_cache

import numpy as np
from scipy.special import expit, logit

from .island_front_model import _capped_odds

SCHEMA = "neutral-cubic-message-v1"
KINDS = ("pool", "straight", "axial")


def inputs(d, p, u, x, a, b, z):
    """Twenty-four local features of the frozen proposal and native inputs."""
    v = p / d
    w = d * x
    r = np.divide(x, u, out=np.zeros_like(x), where=u > 0)
    odds = logit(r.clip(1e-6, 1 - 1e-6))
    f = np.empty((x.size, 24), np.float32)

    def columns():
        yield from (x, u, a, b, r, odds * 0.18)
        yield np.log(d)
        yield np.log1p(4 * p)
        yield np.log1p(v)
        yield np.exp(-3 * v)
        yield np.log1p(np.maximum(p - d * (1 - u), 0))
        yield np.log1p(4 * w)
        yield np.exp(-5 * w)
        yield np.exp(-40 * w)
        yield np.log1p(6 * np.maximum(d * (u - x), 0))
        yield (a - b) * 10
        yield np.abs(a - b) * 10
        yield np.sqrt(np.maximum(w, 0))
        yield np.sqrt(np.maximum(d * (u - x), 0))
        yield (p.mean() - 0.7) * 3
        yield np.log((z + 1) / 7.5) * 4
        yield np.log(len(x) / 8)
        yield np.exp(-(((x - 0.9) / 0.1) ** 2))
        yield np.log(0.001 + w.mean()) * 0.3

    for j, vv in zip(range(f.shape[1]), columns(), strict=True):
        f[:, j] = np.ravel(vv)
    return f, odds


@lru_cache(maxsize=6)
def neighbours(n):
    """Return the six periodic neighbour index arrays, paired by axis."""
    ids = np.arange(n**3, dtype=np.int32).reshape((n,) * 3)
    result = np.stack([np.roll(ids, s, i).ravel() for i in range(3) for s in (1, -1)])
    result.setflags(write=False)
    return result


def _move(m, idx):
    return np.stack([m[j, t] for j, t in enumerate(idx)])


def _run(f, idx, w, kind, *, training=False):
    """Apply one ensemble member. Store intermediates only during training."""
    h = np.tanh(f @ w[0] + w[1])
    saved = [h]
    message = None
    for i in range(2, len(w) - 4, 4):
        ew, eb, vw, vb = w[i : i + 4]
        if message is None or kind == "pool":
            e = h
            message = np.tanh(e @ ew + eb)[idx]
        else:
            pieces = [np.broadcast_to(h, (6, *h.shape)), message]
            if kind == "axial":
                pieces.append(message[np.arange(6) ^ 1])
            e = np.concatenate(pieces, axis=-1)
            message = _move(np.tanh(e @ ew + eb), idx)
        pool = message.mean(0)
        moments = [h, pool, (message * message).mean(0) - pool * pool]
        if kind == "axial":
            moments.append((message[::2] * message[1::2]).mean(0) - pool * pool)
        v = np.concatenate(moments, axis=-1)
        delta = np.tanh(v @ vw + vb)
        h = h + delta
        if training:
            saved.append((e, message, pool, v, delta))
    a = h @ w[-4] + w[-3]
    hidden = a * expit(a)
    score = (hidden @ w[-2] + w[-1])[:, 0]
    return (score, (saved, h, a, hidden)) if training else score


def _forward(features, n, weights, kind):
    """Tile large fields with a complete graph halo, using periodic global indices."""
    if n <= 32:
        return _run(features, neighbours(n), weights, kind)
    depth = (len(weights) - 6) // 4
    tile = 24
    span = np.arange(-depth, tile + depth)
    result = np.empty((n, n, n), np.float32)
    ids = np.arange(n**3).reshape(result.shape)
    for start in np.ndindex(*([(n + tile - 1) // tile] * 3)):
        coord = [tile * i + span for i in start]
        patch = ids[np.ix_(*(r % n for r in coord))]
        score = _run(features[patch.ravel()], neighbours(len(span)), weights, kind)
        region = tuple(slice(i * tile, min(n, (i + 1) * tile)) for i in start)
        interior = tuple(slice(depth, depth + r.stop - r.start) for r in region)
        result[region] = score.reshape(patch.shape)[interior]
    return result.ravel()


def parameters(member):
    """Validate all linear maps before evaluating an externally loaded checkpoint."""
    kind = member["kind"]
    w = [np.asarray(t, np.float32) for t in member["weights"]]
    if kind not in KINDS or len(w) < 10 or (len(w) - 6) % 4 or len(w) > 38:
        raise ValueError("Invalid graph architecture")
    width = w[1].size
    edge = w[3].size
    sizes = [(24, width)]
    for k in range((len(w) - 6) // 4):
        extra = 0 if k == 0 else KINDS.index(kind) * edge
        sizes.extend(
            (
                (width + extra, edge),
                (width + (3 if kind == "axial" else 2) * edge, width),
            )
        )
    sizes.extend(((width, w[-3].size), (w[-3].size, 1)))
    shapes = [shape for source, dest in sizes for shape in ((source, dest), (dest,))]
    if any(
        a.shape != shape or not np.isfinite(a).all()
        for a, shape in zip(w, shapes, strict=True)
    ):
        raise ValueError("Invalid cubic graph weights")
    return w


def correct(head, f, logits, x, u, c, mass):
    """Restore the assigned mass after a directional neural correction."""
    if (
        head.get("schema") != SCHEMA
        or not head.get("members")
        or not 0 < head["gain"] <= 1
    ):
        raise ValueError("Invalid graph residual")
    if not 1e-5 < mass < 0.9999:
        return x
    corr = sum(
        _forward(f, len(x), parameters(m), m["kind"]) for m in head["members"]
    ) / len(head["members"])
    change = head["gain"] * corr.reshape(x.shape)
    trial = _capped_odds(logits + change, u, c, mass)
    if head.get("boundary_guard"):
        from . import island_front_risk as risk
        from . import island_latent_trajectory as decoder

        # Blend after projection, so a constant shift in the input odds
        # cannot change the amount of protection near the threshold.
        midpoint = 0.5 * (x + trial)
        isolated, _, _ = risk._support(midpoint)
        near = np.exp(-(((midpoint - 0.9) / 0.05) ** 2))
        return decoder._project(
            trial + 0.5 * near * (x - trial) - 0.004 * near * isolated, u, c, mass
        )
    return trial


def apply(head, s, c, x, u, mass, before, after, *, redshift):
    """Evaluate a single dose from native fields and frozen proposals."""
    if not 1e-5 < mass < 0.9999:
        return x
    f, odds = inputs(c / c.mean(), s / c.mean(), u, x, before, after, redshift)
    return correct(head, f, odds, x, u, c, mass)
