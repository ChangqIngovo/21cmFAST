"""A soft six-face singleton objective for the active-cell residual network."""

from collections.abc import Callable

import numpy as np
from scipy.special import expit


def _derivative(x: np.ndarray, isolated: np.ndarray, temperature: float) -> np.ndarray:
    """Differentiate temperature times binary cross entropy of isolated centres.

    Columns are the central xHI followed by its six face neighbours. Work in
    log probability to avoid cancellation when all seven margins are large.
    """
    margins = (x.astype(float) - 0.9) / temperature
    margins[:, 1:] *= -1
    log_q = -np.logaddexp(0, -margins).sum(1)
    # d BCE / d log(q) = -1 for a singleton and q/(1-q) otherwise.
    scale = np.full(len(x), -1.0)
    negative = ~isolated
    logp = log_q[negative]
    scale[negative] = np.exp(logp) / np.maximum(-np.expm1(logp), 1.0e-100)
    result = scale[:, None] * expit(-margins)
    result[:, 1:] *= -1
    return result / len(x)


def sampler(samples: list, *, weight: float, batch: int = 64) -> Callable | None:
    """Build local seven-cell training groups in the flat active-row order.

    Only the training pairs enter this table. Non-active neighbours have
    fixed, effectively zero neutral fraction and no trainable derivative.
    """
    if not np.isfinite(weight) or weight < 0 or batch <= 0:
        raise ValueError("Invalid singleton loss settings")
    if weight == 0:
        return None
    groups, labels = [], []
    start = 0
    for f, y in samples:
        active = f.ids
        if np.any(f.upper.ravel()[active] <= 1.0e-5):
            raise ValueError("Unexpected inactive rows")
        idx = np.full(y.shape, -1, np.int32)
        idx.ravel()[active] = np.arange(start, start + len(active))
        start += len(active)
        centres = active[np.maximum(y, f.base).ravel()[active] > 0.65]
        if not len(centres):
            continue
        cells = [centres]
        strides = (y.shape[0] ** 2, y.shape[0], 1)
        for stride in strides:
            pos = centres // stride % len(y)
            cells.extend(
                centres + (((pos + sign) % len(y)) - pos) * stride for sign in (-1, 1)
            )
        ids = np.column_stack(cells)
        mask = y.ravel()[ids] > 0.9
        labels.append(mask[:, 0] & ~mask[:, 1:].any(axis=1))
        groups.append(idx.ravel()[ids])
    if not groups:
        return None
    table, truth = np.concatenate(groups), np.concatenate(labels)

    def draw(rng: np.random.Generator) -> tuple:
        take = rng.integers(len(table), size=batch)
        ids = table[take]
        valid = ids >= 0

        def derivative(values: np.ndarray) -> np.ndarray:
            x = np.zeros(ids.shape, float)
            x[valid] = values
            return weight * _derivative(x, truth[take], 0.015)[valid]

        return ids[valid], derivative

    return draw
