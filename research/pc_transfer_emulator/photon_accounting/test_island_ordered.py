"""Check the ordered encoder against the full static prefix equation."""

import numpy as np
import pytest

from research.pc_analytic_emulator.exposure_features import _offsets

from . import island_ordered as ordered
from . import island_static_model as network

_AXES = (0, 1, 2)


def _fields() -> tuple:
    rng = np.random.default_rng(41203)
    c = rng.lognormal(0, 0.24, size=(8, 8, 8))
    s = rng.lognormal(-1.0, 1.45, size=c.shape) * c
    s *= 0.958 * c.sum() / s.sum()
    return s, c


def _direct(s, c, t, periods, fraction):
    """Compute every periodic prefix on dense arrays without an event order."""
    p, d = s / c.mean(), c / c.mean()
    strong = p > fraction * d
    d = np.where(strong, d, d - p)
    p = np.where(strong, p, 0.0)
    residual = d - p * np.minimum(t, 1)
    b, offsets, weights = _offsets(len(c) * periods, 96)
    moments = np.zeros((13, *c.shape))
    for k, w in enumerate(weights):
        peak = t.copy()
        for j, v in enumerate(offsets[b[k] : b[k + 1]]):
            target = np.roll(t, -v, _AXES)
            duration = np.maximum(0, np.minimum(target, 1) - peak)
            residual -= np.roll(w * p * duration, v, _AXES)
            flux = w * p * (duration > 0)
            gain = flux * (1 - peak)
            fields = (
                gain,
                flux,
                flux * np.maximum(0, 31 / 32 - peak),
                gain + flux / 32,
                gain * (j < 6),
                gain * (peak == t),
                gain**2,
            )
            for row, x in zip(moments[:7], fields, strict=True):
                row += np.roll(x, v, _AXES)
            pooled = np.roll(gain, v, _AXES)
            moments[8] += pooled * (j + 1)
            moments[9] += np.roll(gain * (1 - peak), v, _AXES)
            moments[10] = np.maximum(moments[10], pooled)
            moments[11] += np.roll(gain * (peak > 31 / 32), v, _AXES)
            peak = np.maximum(peak, target)
        moments[7] += w * p * np.maximum(0, 1 - peak)
        moments[12] += w * p * (peak < 1)
    return residual, moments


@pytest.mark.parametrize(("periods", "fraction"), [(1, 0.0), (8, 0.2)])
def test_prefix_equation(periods, fraction):
    """Check terminal residuals and all thirteen moments including the donor reserve."""
    s, c = _fields()
    t, m, history = ordered.encode(
        s, c, directions=96, periods=periods, min_fraction=fraction, extended=True
    )
    assert history.shape == (1,)
    assert 0 <= history[0] < 1.0e-12
    r, expected = _direct(s, c, t, periods, fraction)
    np.testing.assert_allclose(m, expected, atol=1.0e-11)
    np.testing.assert_allclose(r[t < 1], 0, atol=1.0e-11)
    assert r.min() >= -1.0e-11
    np.testing.assert_allclose(
        r, np.maximum(0, (c - s) / c.mean() - m[0]), atol=1.0e-11
    )
    assert r.mean() + s.mean() / c.mean() == pytest.approx(1 + m[7].mean(), abs=1.0e-12)


@pytest.mark.parametrize("rate", [0.0, 0.2, 0.8, 1.0, 1.25])
def test_uniform(rate):
    """Threshold ties in the dense limit must not consume any gain twice."""
    c = np.ones((8, 8, 8))
    f = ordered.prepare(c * rate, c)
    np.testing.assert_allclose(f.base, max(1 - rate, 0.0), atol=1.0e-14)
    assert f.reserve == pytest.approx(max(rate - 1, 0.0), abs=1.0e-13)
    assert f.features.shape == (len(f.ids), 28)


def test_periodicity_and_scaling():
    """Check repeated source images, common units and periodic translations."""
    s, c = _fields()
    shift = (1, -2, 3)
    t, m, _ = ordered.encode(s, c)
    t2, m2, _ = ordered.encode(*(np.roll(16 * a, shift, _AXES) for a in (s, c)))
    np.testing.assert_allclose(t2, np.roll(t, shift, _AXES), atol=1.0e-11)
    np.testing.assert_allclose(m2, np.roll(m, shift, (1, 2, 3)), atol=1.0e-11)


def test_extended():
    """Extended features preserve the original forecast and 28 standard columns."""
    s, c = _fields()
    compact = ordered.prepare(s, c)
    full = ordered.prepare(s, c, extended=True)
    assert full.features.shape == (len(compact.ids), 34)
    np.testing.assert_array_equal(full.ids, compact.ids)
    np.testing.assert_array_equal(full.base, compact.base)
    np.testing.assert_array_equal(full.features[:, :28], compact.features)
    assert np.all(full.features[:, 28:] >= 0)
    assert np.all(full.features[:, 29:32] <= 1.0 + 1.0e-6)
    assert np.all(np.any(full.features[:, 28:] > 0, axis=0))
    empty = ordered.prepare(s * 0, c, extended=True)
    np.testing.assert_array_equal(empty.features[:, 28:], 0)


def test_training_and_projection():
    """A learned correction on ordered features can be deployed without labels."""
    s, c = _fields()
    train = ordered.prepare(s, c)
    head = network.fit([train.training_row(train.base * 0.99)], steps=4)
    field = ordered.prepare(s * 0.955, c)
    x, audit = network.decode(head, field)
    assert np.all((x >= 0) & (x <= field.upper))
    assert audit["relative_photon_residual"] < 1.0e-12
    assert abs(audit["unprojected_defect"]) < 1.0e-12


def test_invalid():
    """Reject invalid geometry, thresholds, shapes and counts before compilation."""
    s, c = _fields()
    for kw in (
        {"extended": 1},
        {"directions": True},
        {"directions": 100},
        {"periods": 2},
        {"periods": 1.0},
        {"redshift": -1.0},
        {"box_len": np.nan},
        {"min_fraction": -0.1},
        {"min_fraction": 1.0},
        {"min_fraction": False},
        {"min_fraction": np.inf},
    ):
        with pytest.raises(ValueError, match="Invalid"):
            ordered.prepare(s, c, **kw)
    for a, b in (
        (s[:5], c),
        (s[..., 1], c[..., 1]),
        (-s, c),
        (s * np.nan, c),
        (s, c * np.inf),
        (s, c * 0),
        (s + 1j, c),
    ):
        with pytest.raises(ValueError, match=r"Invalid|real"):
            ordered.prepare(a, b)


@pytest.mark.parametrize("directions", [96, 384])
def test_first_offset_at_boundary(directions):
    """A corner source sends equal gains through its six periodic faces."""
    c = np.ones((8, 8, 8))
    s = np.zeros_like(c)
    s[0, 0, 0] = 2.0
    _, moments, _ = ordered.encode(s, c, directions=directions, extended=True)
    expected = np.zeros_like(c)
    for axis in _AXES:
        for sign in (-1, 1):
            expected += np.roll(s / 12.0, sign, axis)
    for i in (0, 4, 5, 8):
        np.testing.assert_allclose(moments[i], expected, atol=1.0e-14)
    np.testing.assert_allclose(moments[9], expected / 2, atol=1.0e-14)
    np.testing.assert_array_equal(moments[11], 0)


def test_weak_cutoff():
    """A fractional emitter contributes nonlocally only strictly above the cut."""
    c = np.ones((8, 8, 8))
    s = np.zeros_like(c)
    s[0, 0, 0] = 4000.0
    for rate in (np.nextafter(0.2, 0), 0.2, np.nextafter(0.2, 1)):
        s[1, 0, 0] = rate
        _, m, _ = ordered.encode(s, c, directions=96, periods=1)
        assert (m[7, 1, 0, 0] > 0) == (rate > 0.2)
        absorbed = np.minimum(c, s + m[0]).sum()
        assert m[7].sum() == pytest.approx(s.sum() - absorbed, abs=1.0e-10)


@pytest.mark.parametrize("extended", [False, True])
def test_from_maps(extended):
    """Check channel dispatch and the rate of escaping prefixes at fixed exposure."""
    c = np.ones((8, 8, 8))
    s = c * 1.25
    maps = ordered.encode(s, c, extended=extended)
    assert maps[1].shape == (13 if extended else 8, *c.shape)
    if extended:
        np.testing.assert_allclose(maps[1][12], 1.25, atol=1.0e-13)
        assert maps[1][12].mean() == pytest.approx(1.25)
    field = ordered.from_maps(s, c, maps)
    assert field.features.shape[1] == (34 if extended else 28)
    assert field.reserve == pytest.approx(0.25)
    with pytest.raises(ValueError, match="Invalid ordered maps"):
        ordered.from_maps(s, c, (maps[0], maps[1][:-1], maps[2]))
