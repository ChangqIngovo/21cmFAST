"""Check static spatial features against direct periodic NumPy translations."""

import numpy as np
import pytest

from research.pc_matched.rt import directions

from .island_static import encode

_AXES = (0, 1, 2)


def _path(ray, n):
    """Sort plane crossing distances independently of the packed stencil."""
    planes = np.arange(n // 2 + 1) + 0.5
    distances = np.round(planes[:, None] / np.abs(ray), 10)
    offset = np.zeros(3, dtype=int)
    for distance in np.unique(distances):
        offset += (distances == distance).any(axis=0) * np.sign(ray).astype(int)
        if np.any(offset < -(n // 2)) or np.any(offset >= n // 2):
            break
        yield tuple(offset)


def _one_layer(s, c):
    p, d = s / c.mean(), c / c.mean()
    initial = np.minimum(1.1, d / (p + 1e-15))
    paths = [
        (list(_path(ray, len(c))), weight)
        for ray, weight in zip(*directions(96), strict=True)
    ]
    numerator, denominator = d.copy(), p.copy()
    for offsets, weight in paths:
        donor = np.roll(initial, offsets[0], _AXES)
        incoming = weight * np.roll(p, offsets[0], _AXES) * (initial > donor)
        numerator += incoming * donor
        denominator += incoming
    t = np.minimum(1.1, numerator / (denominator + 1e-14))
    features = np.zeros((8, *s.shape))
    for offsets, weight in paths:
        peak = t.copy()
        for depth, offset in enumerate(offsets):
            prefix = np.roll(peak, offset, _AXES)
            flux = weight * np.roll(p, offset, _AXES)
            gain = flux * np.maximum(1 - prefix, 0)
            features[0] += gain
            features[1] += flux * (prefix < 1)
            features[2] += flux * np.maximum(31 / 32 - prefix, 0)
            features[3] += flux * np.maximum(33 / 32 - prefix, 0)
            features[4] += gain * (depth < 6)
            features[5] += gain * (prefix == np.roll(t, offset, _AXES))
            features[6] += gain**2
            target = np.roll(t, tuple(-i for i in offset), _AXES)
            peak = np.maximum(peak, target)
        features[7] += weight * p * np.maximum(1 - peak, 0)
    return t, features


def test_one_layer():
    """Check all eight channels, including the donor-frame boundary term."""
    s, c = np.random.default_rng(4817).lognormal(size=(2, 8, 8, 8))
    s[s < 0.2] = 0
    t, m, history = encode(s, c, layers=1)
    expected_t, expected_m = _one_layer(s, c)
    assert len(history) == 1
    np.testing.assert_allclose(t, expected_t, atol=5e-7, rtol=1e-6)
    np.testing.assert_allclose(m, expected_m, atol=2e-6, rtol=2e-6)


@pytest.mark.parametrize("rate", [0.0, 0.4, 1.25])
def test_uniform(rate):
    """Check the neutral fraction and reserve for a uniform source per atom."""
    c = np.ones((8, 8, 8))
    t, m, history = encode(rate * c, c, order=384)
    np.testing.assert_allclose(t, min(1.1, 1 / (rate + 1e-15)), atol=1e-7)
    np.testing.assert_allclose(np.clip(1 - rate - m[0], 0, 1), max(1 - rate, 0))
    np.testing.assert_allclose(m[7], max(rate - 1, 0), atol=1e-6)
    assert len(history) < 48
    assert history[-1] == 0


def test_repeated_image_length():
    """Count all image crossings, including returns to the same donor cell."""
    c = np.ones((8, 8, 8))
    _, m, _ = encode(1.25 * c, c, periods=8, layers=1)
    crossings = sum(
        weight * len(list(_path(ray, 8 * len(c))))
        for ray, weight in zip(*directions(96), strict=True)
    )
    np.testing.assert_allclose(m[0], 0.25 * crossings, rtol=5e-6)
    np.testing.assert_allclose(m[7], 0.25, atol=1e-6)


def test_periodic_translation_and_units():
    """Check periodic translations over repeated images and common rescaling."""
    s, c = np.random.default_rng(523).lognormal(size=(2, 8, 8, 8))
    config = {"periods": 8, "layers": 4}
    shift = (-1, 4, 2)
    t, m, h = encode(s, c, **config)
    moved = [np.roll(16 * x, shift, _AXES) for x in (s, c)]
    t2, m2, h2 = encode(*moved, **config)
    np.testing.assert_array_equal(t2, np.roll(t, shift, _AXES))
    np.testing.assert_array_equal(m2, np.roll(m, shift, (1, 2, 3)))
    np.testing.assert_array_equal(h2, h)


def test_thread_invariance():
    """Cover a grid spanning multiple tiles with deterministic lane reductions."""
    s, c = np.random.default_rng(761).lognormal(size=(2, 16, 16, 16))
    one = encode(s, c, threads=1)
    four = encode(s, c, threads=4)
    for a, b in zip(one, four, strict=True):
        np.testing.assert_array_equal(a, b)


def test_invalid_inputs():
    """Reject unphysical fields and unsupported configurations before encoding."""
    p = np.ones((8, 8, 8))
    for kw in (
        {"threads": 0},
        {"threads": 33},
        {"threads": True},
        {"order": 98},
        {"periods": 2},
        {"layers": 0},
        {"layers": 97},
    ):
        with pytest.raises(ValueError, match="geometry"):
            encode(p, p, **kw)
    for s, c in (
        (-p, p),
        (p, 0 * p),
        (p * np.nan, p),
        (p, p * np.inf),
        (p + 1j, p),
        (p, p + 1j),
        (p, p[:4]),
        (p[:4], p[:4]),
    ):
        with pytest.raises(ValueError, match=r"field|complex|real"):
            encode(s, c)
