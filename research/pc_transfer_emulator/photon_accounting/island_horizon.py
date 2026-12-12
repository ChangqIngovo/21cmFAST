"""Fit the early escape correction from pooled exposure thresholds."""

import ctypes
import hashlib
import subprocess
import tempfile
from functools import lru_cache
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
from scipy.linalg import solve

from . import island_exposure as encoder

SCHEMA = "source-weighted-horizon-v1"
RECIPES = {"cubic": (12, 3, 10.0), "broad": (18, 2, 10.0)}


@lru_cache(maxsize=1)
def _kernel():
    with tempfile.TemporaryDirectory(prefix="island_pool_") as folder:
        output = Path(folder) / "pool.so"
        subprocess.run(
            [
                "g++",
                "-O3",
                "-std=c++17",
                "-shared",
                "-fPIC",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                str(output),
            ],
            check=True,
        )
        fn = ctypes.CDLL(str(output)).pool_horizon
        fn.argtypes = [ctypes.c_void_p] * 5
        fn.restype = ctypes.c_int
        return fn


def pool(s, t):
    """Sum piecewise linear responses of fixed periodic max filters."""
    if (
        t.shape != (8, 8, 8)
        or s.shape != t.shape
        or not np.isfinite(s).all()
        or s.min() < 0
        or not s.mean() > 0
        or not np.isfinite(t).all()
        or t.min() < 0
    ):
        raise ValueError("Invalid source or activation cube")
    offsets, weight = encoder._stencils(8, 1536, 76)
    values = np.zeros((1100, 2), float)
    threshold = np.ascontiguousarray(t, dtype=float)
    source = np.ascontiguousarray(s / s.mean(), dtype=float)
    if _kernel()(
        *[a.ctypes.data for a in (offsets, weight, threshold, source, values)]
    ):
        raise ValueError("Invalid horizon filter")
    m = np.cumsum(values, axis=0)
    return np.maximum(0, np.r_[0, np.arange(1, 1101) * 0.001 * m[:, 0] - m[:, 1]])


def _design(curves, e, count):
    curves = np.broadcast_to(curves, (len(e), 1101))
    i = np.arange(len(e))
    j = np.rint(1000 * e).astype(int)
    raw = curves[i, j]
    features = [e, np.log(1.0e-7 + raw)]
    for k in (2, 5, 10, 20, 30):
        features.extend(
            np.log(1.0e-7 + curves[i, j + a * k]) - features[1] for a in (-1, 1)
        )
    features.extend(
        np.log(1.0e-7 + curves[:, k]) for k in (870, 925, 970, 990, 1010, 1025)
    )
    return np.stack(features[:count], axis=1), raw


def _poly(x, degree):
    return np.column_stack(
        [
            np.prod(x[:, indices], axis=1)
            for k in range(1, degree + 1)
            for indices in combinations_with_replacement(range(x.shape[1]), k)
        ]
    )


def fit_rows(rows, recipe):
    """Learn a ridge map for log reserve ratios at subcritical doses."""
    count, degree, ridge = RECIPES[recipe]
    ids, e, q, curves = map(
        np.asarray, zip(*[r for r in rows if r[1] <= 1.009], strict=True)
    )
    x, raw = _design(curves, e, count)
    mu = x.mean(0)
    scale = np.maximum(x.std(0), 1.0e-8)
    matrix = _poly((x - mu) / scale, degree)
    y = np.log((q + 1.0e-8) / (raw + 1.0e-8))
    offset = matrix.mean(0)
    matrix -= offset
    w = solve(
        matrix.T @ matrix + ridge * np.eye(matrix.shape[1]),
        matrix.T @ (y - y.mean()),
        assume_a="pos",
    )
    return {
        "schema": SCHEMA,
        "training_seeds": sorted(set(map(int, ids))),
        "recipe": recipe,
        "mean": mu.tolist(),
        "scale": scale.tolist(),
        "bias": float(y.mean() - offset @ w),
        "coef": w.tolist(),
    }


def examples(records):
    """Yield one scalar label per full trajectory on the registered geometry."""
    cache = {}
    for row in records:
        s, c = row["s"], row["c"]
        if len(c) != 8 or row["redshift"] != 6.5:
            continue
        if (row["directions"], row["periods"], row["stages"][-1]) != (1536, 8, 32):
            raise ValueError("Wrong training reference")
        key = hashlib.sha256(
            np.round(s / s.mean(), 10).tobytes() + c.tobytes()
        ).digest()
        if key not in cache:
            t, _ = encoder.encode(s / c.mean(), c / c.mean())
            cache[key] = pool(s, t)
        yield row["seed"], s.sum() / c.sum(), row["unabsorbed_per_H"][-1], cache[key]


def predict(head, curves, e):
    """Evaluate the fit before tapering to the inventory near completion."""
    if head.get("schema") != SCHEMA:
        raise ValueError("Invalid horizon fit")
    count, degree, _ = RECIPES[head["recipe"]]
    x, raw = _design(curves, e, count)
    z = _poly((x - head["mean"]) / head["scale"], degree)
    change = np.clip(z @ head["coef"] + head["bias"], -0.5, 0.8)
    return np.maximum(0, np.exp(change) * (raw + 1.0e-8) - 1.0e-8)


def refine(head, grid, reserve, s, thresholds):
    """Return a tapered correction before the monotone inventory projection."""
    curves = pool(s, thresholds)
    j = np.arange(750, 1001) / 1000.0
    candidate = np.interp(grid, j, predict(head, curves, j))
    gain = np.clip(np.minimum((grid - 0.78) / 0.04, (0.99 - grid) / 0.025), 0, 1)
    return reserve + gain * (candidate - reserve)
