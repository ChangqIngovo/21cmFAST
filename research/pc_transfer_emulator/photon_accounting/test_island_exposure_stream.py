"""Compare single-exposure OpenMP features with the pilot implementation."""

import numpy as np
import pytest

from . import island_exposure as reference
from . import island_exposure_stream as stream


@pytest.mark.parametrize("n", [8, 16])
def test_stream_dose_and_rotation(n: int) -> None:
    """Check all bands, the knot endpoints, interpolation and cube rotation."""
    rng = np.random.default_rng(90012 + n)
    p, d = rng.lognormal(sigma=0.8, size=(2, n, n, n))
    p[p < 0.35] = 0.0
    config = {"order": 96, "length": 65, "layers": 6}
    t, profile = reference.encode(p, d, **config)
    for e in (0.0, 1 / 256, 0.7094, 1.0, 140 / 128):
        ts, blocks = stream.encode(p, d, e, **config)
        np.testing.assert_array_equal(ts, t)
        np.testing.assert_allclose(
            blocks, reference.collapse(profile, e), rtol=1e-12, atol=5e-12
        )
    e = 0.953
    ts, blocks = stream.encode(p, d, e, **config)
    t2, b2 = stream.encode(p, d, e, threads=2, **config)
    np.testing.assert_array_equal(ts, t2)
    np.testing.assert_array_equal(blocks, b2)
    tr, br = stream.encode(np.rot90(p), np.rot90(d), e, threads=2, **config)
    np.testing.assert_allclose(tr, np.rot90(t), atol=5e-12, rtol=1e-12)
    np.testing.assert_allclose(
        br, np.rot90(blocks, axes=(1, 2)), atol=5e-12, rtol=1e-12
    )


def test_stream_default() -> None:
    """Match the production stencil, including ray termination on a small cube."""
    rng = np.random.default_rng(541400)
    p, d = rng.lognormal(size=(2, 8, 8, 8))
    e = 1.012
    t, profile = reference.encode(p, d)
    ts, blocks = stream.encode(p, d, e, threads=2)
    np.testing.assert_array_equal(t, ts)
    np.testing.assert_allclose(
        blocks, reference.collapse(profile, e), atol=5e-12, rtol=1e-12
    )


def test_stream_large_cube() -> None:
    """Exercise 128³ addressing and periodic boundaries at low angular order."""
    p = np.ones((128,) * 3)
    d = p.copy()
    p[0, 0, 0] = 6.0
    t, bands = stream.encode(p, d, 0.5, threads=2, order=96, length=1, layers=1)
    assert t.shape == d.shape
    assert bands.shape == (6, 128, 128, 128, 5)
    expected = (0.5 * p.max() / p.mean() - 1) / 6
    assert bands[0, -1, 0, 0, 0] == pytest.approx(expected, abs=1e-12, rel=1e-12)
    assert np.count_nonzero(bands[0, ..., 0]) == 6
    assert not np.any(bands[1:])


def test_stream_invalid_arguments() -> None:
    """Reject unsupported stencils, grids, exposures and worker counts."""
    p = np.ones((8,) * 3)
    for kw in (
        {"threads": 0},
        {"threads": 33},
        {"threads": 1.25},
        {"order": 97},
        {"length": 129},
        {"layers": 49},
    ):
        with pytest.raises(ValueError, match="inputs"):
            stream.encode(p, p, 1.0, **kw)
    for e in (np.inf, np.nan, -0.001, 1.1):
        with pytest.raises(ValueError, match="outside"):
            stream.encode(p, p, e)
    for bad in (p * -1.0, p * 0.0, p * np.nan, p[::2], np.ones((12,) * 3)):
        with pytest.raises(ValueError, match="inputs"):
            stream.encode(bad, bad, 0.8)
