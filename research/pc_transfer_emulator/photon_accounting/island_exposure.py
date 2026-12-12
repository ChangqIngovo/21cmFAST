"""A fixed spatial encoder and a learned residual for the ordered decoder.

This experimental encoder is intentionally limited to the 8 and 16 cell
cubes at 2 cMpc, eight box lengths. It evaluates static max-pooled features
of normalized source and density once, independently of requested doses.
"""

import ctypes
import subprocess
import tempfile
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter
from scipy.special import expit, logit

from research.pc_matched.rt import directions

from .island_front_model import _capped_odds

SCHEMA = "neutral-pooled-exposure-v1"


@lru_cache(maxsize=1)
def _kernel():
    with tempfile.TemporaryDirectory(prefix="island_encoder_") as folder:
        output = Path(folder) / "encoder.so"
        subprocess.run(
            [
                "g++",
                "-std=c++17",
                "-O3",
                "-fPIC",
                "-shared",
                str(Path(__file__).with_suffix(".cpp")),
                "-o",
                str(output),
            ],
            check=True,
        )
        lib = ctypes.CDLL(str(output))
        fn = lib.activation_features
        fn.argtypes = [ctypes.c_int] * 4 + [ctypes.c_void_p] * 6
        fn.restype = ctypes.c_int
        return fn


@lru_cache(maxsize=6)
def _stencils(n, order, length):
    vectors, weights = directions(order)
    step = 1 / np.abs(vectors)
    edge = 0.5 * step
    at = np.zeros_like(vectors, dtype=int)
    offsets = np.empty((order, length), np.int32)
    for j in range(length):
        advance = edge <= edge.min(axis=1)[:, None] + 1.0e-10
        at += np.sign(vectors).astype(int) * advance
        edge += advance * step
        offsets[:, j] = np.where(
            np.max(np.abs(at), axis=1) >= 4 * n, -1, (at % n) @ [n * n, n, 1]
        )
    return offsets, np.ascontiguousarray(weights, dtype=np.float64)


def encode(p, d, order=1536, length=76, layers=18):
    """Build the activation thresholds and all hinge moments once per source shape."""
    n = len(d)
    if (
        n not in (8, 16)
        or d.shape != (n, n, n)
        or p.shape != d.shape
        or order not in (96, 384, 1536)
        or not 1 <= length <= 128
        or not 1 <= layers <= 48
        or not np.isfinite(p).all()
        or not np.isfinite(d).all()
        or np.min(d) <= 0
        or np.min(p) < 0
        or p.mean() <= 0
    ):
        raise ValueError("Invalid exposure encoder inputs")
    density = np.ascontiguousarray(d / d.mean(), dtype=np.float64)
    unit = np.ascontiguousarray(p / p.mean(), dtype=np.float64)
    thresholds = np.empty_like(density)
    profile = np.zeros((n, n, n, 6, 141, 5), dtype=np.float64)
    offsets, w = _stencils(n, order, length)
    status = _kernel()(
        n,
        length,
        order,
        layers,
        *[v.ctypes.data for v in (offsets, w, density, unit, thresholds, profile)],
    )
    if status or not np.isfinite(thresholds).all() or not np.isfinite(profile).all():
        raise ValueError("Exposure encoder failed")
    return thresholds, profile


def collapse(profile, e):
    """Evaluate the six distance bands at an intensity below 140/128."""
    if not 0 <= e <= 140 / 128:
        raise ValueError("Requested exposure is outside the encoder grid")

    def moments(j):
        a, b, h, v, z = np.moveaxis(profile[..., j, :], -1, 0)
        f = j / 128.0
        return np.stack(
            (
                np.maximum(a * f - b, 0.0),
                a * f,
                (profile[..., min(140, j + 4), 0] - profile[..., max(0, j - 4), 0]) * f,
                np.maximum(v * f - z, 0.0),
                h * f,
            ),
            axis=-1,
        )

    j = min(139, int(128 * e))
    return np.moveaxis(
        moments(j) * (j + 1 - 128 * e) + moments(j + 1) * (128 * e - j), -2, 0
    )


def features(p, d, t, blocks, x, z):
    """Combine onset, local source excess, and two periodic smoothing scales."""
    u = (1 - p / d).clip(0)
    zsum = blocks.sum(0)
    r = 1 - (p + zsum[..., 0]) / d
    g = r.clip(0, 1)
    m = (d * x).mean()
    o = np.ones_like(d)
    a = [
        x,
        u,
        g,
        np.log(d),
        np.log(p + 0.0001),
        np.log((p + 0.0001) / d),
        np.sqrt(u - x.clip(0, u)),
        np.exp(-10 * d * x),
        np.exp(-100 * d * x),
        np.exp(-10 * x),
        np.sqrt(x),
        x - g,
        np.tanh(10 * (x - g)),
        np.tanh(20 * r),
        np.tanh(100 * (1 - t)),
        np.tanh(12 * (1 - t)),
        np.log(m + 0.00001) * o * 0.25,
        o * p.mean(),
        o * (z - 6.5),
    ]
    for q in (zsum, *blocks):
        b, f, e, s, h = q.transpose(3, 0, 1, 2)
        a.extend(
            (
                np.log1p(b * 30),
                np.log1p(40 * f),
                np.log1p(50 * e),
                np.log1p(30 * h),
                np.log1p(30 * s),
            )
        )
    for sigma in (0.6, 1.5):
        a.extend(
            gaussian_filter(v, sigma, mode="wrap")
            for v in (x, g, g - x, np.log(d), np.log(p + 0.001), np.exp(-40 * x * d))
        )
    return np.stack([v.ravel() for v in a], axis=1).astype("f"), g, u


def prepare(s, c, *, redshift, box_len, periods):
    """Reject geometry extrapolation before allocating any feature buffers."""
    if len(c) not in (8, 16) or box_len != 2 * len(c) or periods != 8:
        raise ValueError("The static exposure fit is limited to the pilot geometry")
    return encode(s / c.mean(), c / c.mean())


def correct(head, f, x, g, u, d, mass):
    """Map the network residual to the prescribed neutral mass within local bounds."""
    w = [np.asarray(v, dtype="f") for v in head["weights"]]
    h = ((f - head["center"]) / head["std"]).astype("f")
    for i in (0, 2):
        h = h @ w[i] + w[i + 1]
        h = h * expit(h)
    r = (h @ w[4] + w[5]).reshape(d.shape)
    ref = (1 - head["alpha"]) * x + head["alpha"] * g
    scale = 0.006 + 0.044 * np.sqrt(np.maximum(0, 4 * ref * (1 - ref)))
    value = (ref + r * scale).clip(0, u)
    raw = np.where((x > 1.0e-5) | (g > 1.0e-5), value, x)
    logits = logit((raw / np.maximum(u, 1.0e-12)).clip(1e-7, 1 - 1e-7))
    return _capped_odds(logits, u, d, mass)


def apply(head, s, c, x, upper, mass, *, redshift, box_len, periods, context=None):
    """Blend the forecast and residual, with continuous early-onset weighting."""
    if head.get("schema") != SCHEMA or not 0 < head["gain"] <= 1:
        raise ValueError("Invalid exposure readout")
    p = s / c.mean()
    d = c / c.mean()
    e = p.mean()
    if e <= 0.25 or e >= 1.075 or mass <= 1.0e-5:
        return x
    if context is None:
        context = prepare(s, c, redshift=redshift, box_len=box_len, periods=periods)
    time, profile = context
    f, g, _ = features(p, d, time / e, collapse(profile, e), x, redshift)
    value = correct(head, f, x, g, upper, d, mass)
    gain = head["gain"] * min(1.0, (e - 0.25) / 0.15)
    return (1.0 - gain) * x + gain * value
