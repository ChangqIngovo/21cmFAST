"""Check the raw activation-event field and its independent photon ledger."""

import numpy as np
import pytest

from . import island_event as event
from .test_island_ordered_model import _inputs


def _check(s: np.ndarray, c: np.ndarray, x: np.ndarray, audit: dict) -> None:
    """Rebuild the balance from physical units before any mass projection."""
    assert x.shape == c.shape
    assert np.isfinite(x).all()
    assert np.all((x >= 0) & (x <= 1))
    atoms = c.sum(dtype=np.longdouble)
    emitted = s.sum(dtype=np.longdouble)
    absorbed = (c * (1 - x)).sum(dtype=np.longdouble)
    escaped = audit["exit_per_H"]
    assert 0 <= escaped <= emitted / atoms + 1e-12
    defect = float((emitted - absorbed) / atoms - escaped)
    assert abs(defect) < 1e-11
    assert abs(audit["raw_defect_per_H"]) == pytest.approx(
        abs(defect), rel=0, abs=2e-14
    )
    assert 0 <= audit["max_unspent"] < 1e-10
    assert 0 <= audit["max_overdraw"] < 1e-10
    assert 0 <= audit["pool_pages"] <= audit["pool_limit"]


def test_uniform_surplus() -> None:
    """Count all escaped yield once when a dense field opens simultaneously."""
    c = np.ones((8,) * 3)
    s = 2 * c
    x, audit = event.encode(s, c)
    _check(s, c, x, audit)
    np.testing.assert_allclose(x, 0, atol=1e-13, rtol=0)
    assert audit["exit_per_H"] == pytest.approx(1.0, abs=1e-12, rel=0)


@pytest.mark.parametrize("fraction", [0.0, 0.02, 0.03, 0.5])
def test_local_absorption(fraction: float) -> None:
    """Zero yield and subcritical sources do not generate an outgoing front."""
    c = np.ones((8,) * 3)
    s = np.zeros_like(c)
    s[0] = fraction
    x, audit = event.encode(s, c, min_fraction=0.03)
    _check(s, c, x, audit)
    np.testing.assert_allclose(x, 1 - s, atol=1e-14, rtol=0)
    assert audit["exit_per_H"] == 0


@pytest.mark.parametrize("directions", [96, 384])
def test_first_step_wraps(directions: int) -> None:
    """Divide a corner donor's one excess unit among its six periodic neighbours."""
    c = np.ones((8,) * 3)
    s = np.zeros_like(c)
    s[0, 0, 0] = 2
    x, audit = event.encode(s, c, directions=directions)
    _check(s, c, x, audit)
    expected = np.ones_like(c)
    expected[0, 0, 0] = 0
    for axis in range(3):
        for sign in (-1, 1):
            expected -= np.roll(s / 12, sign, axis=axis)
    np.testing.assert_allclose(x, expected, atol=1e-11, rtol=0)


@pytest.mark.parametrize("directions", [96, 384])
def test_translation_and_units(directions: int) -> None:
    """Re-index a clumpy source field and change its common physical units."""
    s, c = _inputs(8821)
    axes = (0, 1, 2)
    shift = (1, -2, 3)
    x, audit = event.encode(s, c, directions=directions)
    _check(s, c, x, audit)
    assert audit["pool_pages"] > 0
    a, b = (np.roll(8 * v, shift, axes) for v in (s, c))
    y, other = event.encode(a, b, directions=directions)
    _check(a, b, y, other)
    np.testing.assert_allclose(y, np.roll(x, shift, axes), atol=1e-9, rtol=0)
    assert other["exit_per_H"] == pytest.approx(audit["exit_per_H"], abs=1e-10, rel=0)


def test_invalid_inputs() -> None:
    """Reject invalid arrays, donor cuts and angular geometry before evaluation."""
    s, c = _inputs(735)
    for a, b in (
        (s[:7, :7, :7], c[:7, :7, :7]),
        (s[:-1], c),
        (s[:, 0], c[:, 0]),
        (-s, c),
        (s * np.nan, c),
        (s, c * np.inf),
        (s, c * 0),
        (s + 1j, c),
    ):
        with pytest.raises(ValueError, match=r"(?i)invalid|real|expected"):
            event.encode(a, b)
    for cut in (-0.01, 1.0, np.inf, False):
        with pytest.raises(ValueError, match=r"(?i)cut|fraction|invalid"):
            event.encode(s, c, min_fraction=cut)
    for directions in (50, 384.0, True):
        with pytest.raises(ValueError, match=r"(?i)direction|angular|invalid"):
            event.encode(s, c, directions=directions)


def test_thin_site_relative_balance() -> None:
    """Do not round away a small positive neutral column at low density."""
    c = np.ones((8,) * 3)
    c[0] = 1e-15
    s = np.zeros_like(c)
    s[0] = 0.05 * c[0]
    x, audit = event.encode(s, c, directions=96)
    _check(s, c, x, audit)
    assert np.min(x[0]) >= 0.94
