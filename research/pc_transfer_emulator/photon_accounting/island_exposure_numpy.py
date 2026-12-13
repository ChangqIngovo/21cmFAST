"""NumPy training for the two-hidden-layer pooled-exposure readout.

The caller supplies uniformly sampled native cells. Feature statistics cover
all supplied cells, while the optimizer samples uniformly with replacement
from the active subset across all fields. The initialization and sampling
use a local NumPy generator, so seeds are specific to this implementation.
"""

from collections.abc import Callable

import numpy as np


def _data(rows, alpha, factor, columns: int = 66):
    """Accumulate statistics without concatenating entire feature cubes."""
    total = np.zeros(columns)
    squared = np.zeros(columns)
    count = 0
    groups = []
    for f, x, g, u, d, y in rows:
        f = np.asarray(f, dtype=np.float32)
        values = [np.asarray(a, dtype=np.float32).ravel() for a in (x, g, u, d, y)]
        if (
            f.ndim != 2
            or f.shape[1] != columns
            or not np.isfinite(f).all()
            or any(a.size != len(f) or not np.isfinite(a).all() for a in values)
        ):
            raise ValueError(
                f"Expected {columns} finite features and matching cell arrays"
            )
        x, g, u, d, y = values
        if np.any(d <= 0) or any(np.any((a < 0) | (a > 1)) for a in (x, g, u, y)):
            raise ValueError("Invalid density or neutral fraction")
        count += len(f)
        total += f.sum(0, dtype=np.float64)
        squared += np.einsum("ij,ij->j", f, f, dtype=np.float64)
        ids = np.flatnonzero((u > 1.0e-5) & ((x > 1.0e-5) | (g > 1.0e-5)))
        if ids.size:
            ref = (1 - alpha) * x[ids] + alpha * g[ids]
            groups.append((f, ids, ref, y[ids]))
    if not groups:
        raise ValueError("No active exposure samples")
    center = total / count
    std = np.sqrt(np.maximum(squared / count - center**2, 0.02**2))
    n = sum(len(ids) for _, ids, _, _ in groups)
    features = np.empty((n, columns), np.float32)
    loss = np.empty((n, 4), np.float32)
    start = 0
    for f, ids, ref, y in groups:
        end = start + len(ids)
        features[start:end] = f[ids]
        scale = 0.006 + 0.044 * np.sqrt(np.maximum(0, 4 * ref * (1 - ref)))
        weight = 1 + factor * np.exp(-(((y - 0.9) / 0.08) ** 2))
        loss[start:end] = np.column_stack((ref, scale, y, weight))
        start = end
    features -= center
    features /= std
    return center, std, features, loss


def _initial(rng, width, columns: int = 66):
    """Match the fan-in uniform initialization of the original linear layers."""
    weights = []
    for source, dest in ((columns, width), (width, width), (width, 1)):
        bound = float(source) ** -0.5
        weights.extend(
            rng.uniform(-bound, bound, shape).astype(np.float32)
            for shape in ((source, dest), (dest,))
        )
    return weights


def _silu(a):
    sigmoid = 1 / (1 + np.exp(-np.clip(a, -80, 80)))
    return a * sigmoid, sigmoid * (1 + a * (1 - sigmoid))


def _gradient(weights, f, loss, smooth=0.0025, auxiliary: tuple | None = None):
    """Differentiate the weighted smooth absolute error before mass projection."""
    w0, b0, w1, b1, w2, b2 = weights
    h0, d0 = _silu(f @ w0 + b0)
    h1, d1 = _silu(h0 @ w1 + b1)
    pred = (h1 @ w2 + b2).ravel()
    ref, scale, y, weight = loss.T
    delta = ref + scale * pred - y
    if auxiliary is None:
        out = weight * scale * delta / np.hypot(delta, smooth) / len(f)
    else:
        n, derivative = auxiliary
        out = np.empty_like(pred)
        out[:n] = weight[:n] * scale[:n] * delta[:n] / np.hypot(delta[:n], smooth) / n
        out[n:] = scale[n:] * derivative(ref[n:] + scale[n:] * pred[n:])
    out = out[:, None]
    h1_grad = (out @ w2.T) * d1
    h0_grad = (h1_grad @ w1.T) * d0
    return (
        f.T @ h0_grad,
        h0_grad.sum(0),
        h0.T @ h1_grad,
        h1_grad.sum(0),
        h1.T @ out,
        out.sum(0),
    )


def fit(
    rows,
    *,
    steps=4000,
    seed=71250,
    width=48,
    alpha=1.0,
    factor=1.0,
    rate=0.0025,
    smooth=0.0025,
    columns: int = 66,
    extra_batch: Callable | None = None,
):
    """Fit a SiLU residual with AdamW and cosine learning-rate decay.

    Each row contains features, the parent prediction, the exposure proposal,
    the upper bound, density, and target xHI in the same cell order. The caller
    samples cells before calling this function. The cosine schedule starts at
    rate and ends at 0.0002. The smooth parameter controls the transition from
    quadratic to absolute error in xHI units. The returned JSON-compatible
    parameters go directly to island_exposure.correct. The columns
    argument sets the expected feature count and first layer fan-in.
    Optionally, extra_batch(rng) returns additional active-row indices
    and a derivative of a joint loss with respect to their predicted xHI.
    Its samples do not dilute the original absolute-error batch.
    """
    if (
        type(columns) is not int
        or columns < 1
        or not isinstance(steps, (int, np.integer))
        or steps < 1
        or not isinstance(width, (int, np.integer))
        or width < 1
        or not 0 <= alpha <= 1
        or not np.isfinite(factor)
        or factor < 0
        or not np.isfinite(rate)
        or rate <= 0
        or not np.isfinite(smooth)
        or smooth <= 0
    ):
        raise ValueError("Invalid exposure training parameters")
    center, std, f, loss = _data(rows, float(alpha), float(factor), columns)
    rng = np.random.default_rng(seed)
    params = _initial(rng, width, columns)
    first = [np.zeros_like(p) for p in params]
    second = [np.zeros_like(p) for p in params]
    extra_rng = np.random.default_rng(seed + 1) if extra_batch is not None else None
    for k in range(1, steps + 1):
        ids = rng.integers(len(f), size=512)
        auxiliary = None
        if extra_batch is not None:
            other, derivative = extra_batch(extra_rng)
            auxiliary = len(ids), derivative
            ids = np.concatenate((ids, other))
        grads = _gradient(params, f[ids], loss[ids], smooth=smooth, auxiliary=auxiliary)
        lr = 0.0002 + 0.5 * (rate - 0.0002) * (1 + np.cos(np.pi * (k - 1) / steps))
        # Decoupled weight decay applies to the biases too. Use the rate
        # for the current step, then advance the cosine schedule.
        for p, m, v, g in zip(params, first, second, grads, strict=True):
            m *= 0.9
            m += 0.1 * g
            v *= 0.999
            v += 0.001 * g * g
            p *= 1 - 0.01 * lr
            p -= (lr / (1 - 0.9**k)) * m / (np.sqrt(v / (1 - 0.999**k)) + 1.0e-8)
    if any(not np.isfinite(p).all() for p in params):
        raise ValueError("Non-finite exposure fit")
    return {
        "center": center.tolist(),
        "std": std.tolist(),
        "alpha": float(alpha),
        "weights": [p.tolist() for p in params],
    }
