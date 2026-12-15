"""Checks for projection, periodic morphology and non-commuting products."""

import json

import numpy as np
import pytest

from .c2ray_grid_checks import compare_fields, project
from .c2ray_original import _power


def _fields(x, c=None):
    return {
        "xHI": x,
        "capacity": np.ones_like(x) if c is None else c,
        "temperature_K": np.full_like(x, 1e4),
    }


@pytest.mark.parametrize(("m", "n"), [(24, 16), (24, 32), (32, 24), (16, 16)])
def test_overlap_history(m, n):
    a = np.random.default_rng(107031).random((2, m, m, m))
    actual = project(a, n)
    # Independent integration on a common fine lattice.
    fine = int(np.lcm(m, n))
    b = a
    for axis in (1, 2, 3):
        b = b.repeat(fine // m, axis=axis)
    expected = b.reshape(2, n, fine // n, n, fine // n, n, fine // n).mean(
        axis=(2, 4, 6)
    )
    np.testing.assert_allclose(actual, expected, rtol=1e-14)
    np.testing.assert_allclose(actual.mean(axis=(1, 2, 3)), a.mean(axis=(1, 2, 3)))
    np.testing.assert_array_equal(actual[1], project(a[1], n))


def test_neutral_mass_product_before_projection():
    # Volume xHI and density both project to constants. Their native product
    # varies with sub-cell correlations, producing a measurable PS difference.
    n = 16
    rng = np.random.default_rng(11)
    modulation = project(rng.uniform(-0.4, 0.4, (n,) * 3), 2 * n)
    x = np.full_like(modulation, 0.5)
    x[::2] = 1
    x[1::2] = 0
    c = 1 + modulation * (2 * x - 1)
    out = compare_fields(_fields(x, c), _fields(x, c * 2), n)
    assert out["MAE_xHI"] == out["delta_mass_pp"] == 0
    assert out["max_raw_error_pct"] == pytest.approx(300)
    assert out["max_normalized_error_pct"] == pytest.approx(0)
    assert not out["power_undefined"] and not out["both_primary_pass_5pct"]
    # The same native brightness supplied as a coarse field gives identical PS.
    coarse = project(x * c, n)
    result = compare_fields(_fields(x, c), _fields(coarse), n)
    assert result["max_raw_error_pct"] == pytest.approx(0)
    assert result["both_primary_pass_5pct"]
    assert result["MAE_xHI"] > 0
    json.dumps(result, allow_nan=False)


def test_periodic_islands_and_original_power():
    a = np.zeros((16,) * 3)
    a[0, 1, 1] = a[-1, 1, 1] = 1
    a[2, 3, 4] = 0.9
    b = np.zeros_like(a)
    b[8, 2, 3] = 1
    c = np.random.default_rng(21).uniform(1, 2, a.shape)
    candidate = _fields(b, c)
    candidate["temperature_K"] += 5
    out = compare_fields(_fields(a, c), candidate, 16)
    assert out["missed_islands"] == out["false_islands"] == 1
    assert out["changed_neutral_grids"] == 3
    assert out["delta_volume_pp"] == pytest.approx(-190 / a.size)
    assert out["delta_mass_pp"] == pytest.approx(100 * np.average(b - a, weights=c))
    assert out["delta_mean_T_K"] == out["MAE_T_K"] == 5
    for key, value in _power(a, b, c, 256.0).items():
        assert out[key] == value


def test_no_power_or_zero_mean_never_pass():
    clear = _fields(np.zeros((16,) * 3))
    other = _fields(np.random.default_rng(2).random((16,) * 3))
    for pair in ((clear, other), (other, clear), (clear, clear)):
        out = compare_fields(*pair, 16)
        assert out["power_undefined"]
        assert out["max_normalized_error_pct"] is None
        assert not out["both_primary_pass_5pct"]
        json.dumps(out, allow_nan=False)


def test_invalid_geometry_or_gas():
    with pytest.raises(ValueError):
        project(np.ones((2, 3, 2)), 4)
    good = _fields(np.ones((16,) * 3))
    with pytest.raises(ValueError):
        compare_fields(good, dict(good, capacity=np.zeros((16,) * 3)), 16)
