"""Static priority features preserve the archived continuous encoder."""

import numpy as np
import pytest

from . import island_ordered as ordered
from . import island_priority as priority
from .test_island_ordered_model import _inputs


@pytest.mark.parametrize("directions", [96, 384])
def test_continuous_replay(directions: int) -> None:
    """Freeze the original geometry and order exactly when collecting extra channels."""
    s, c = _inputs(8821)
    maps = ordered.encode(s, c, directions=directions, extended=True)
    new, p = priority.encode(s, c, directions=directions)
    for left, right in zip(maps, new, strict=True):
        np.testing.assert_array_equal(left, right)
    assert np.isfinite(p).all()
    assert np.all(p >= 0)
    assert np.all(p <= 1)
    assert np.max(np.abs(ordered.from_maps(s, c, new).base - p)) > 1e-5
    shifted = [np.roll(a, 1, axis=0) for a in (s, c)]
    q = priority.encode(*shifted, directions=directions)[1]
    np.testing.assert_allclose(q, np.roll(p, 1, axis=0), rtol=0, atol=1e-10)


def test_no_activated_source() -> None:
    """A dormant source field has no path competition."""
    c = np.ones((8,) * 3)
    s = np.zeros_like(c)
    s[0] = 0.5
    _, p = priority.encode(s, c)
    np.testing.assert_allclose(p, 1 - s, atol=1e-14, rtol=0)
    with pytest.raises(ValueError, match="directions"):
        priority.encode(s, c, directions=50)


def test_donor_ablation() -> None:
    """The extra static map can retain emitters down to 3 percent of capacity."""
    s, c = _inputs(987)
    s += 0.08 * c
    maps, y = priority.encode(s, c, min_fraction=0.03)
    old = ordered.encode(s, c, min_fraction=0.03, extended=True)
    for a, b in zip(maps, old, strict=True):
        np.testing.assert_array_equal(a, b)
    assert np.any(abs(y - priority.encode(s, c)[1]) > 1e-4)
    with pytest.raises(ValueError, match="cutoff"):
        priority.encode(s, c, min_fraction=-1)


def test_finite_depth_still_freezes_onsets() -> None:
    """Changing the transfer response must leave all continuous descriptors fixed."""
    s, c = _inputs(121)
    expected, opaque = priority.encode(s, c, min_fraction=0.03)
    actual, finite = priority.encode(s, c, min_fraction=0.03, effective_depth=110.0)
    for x, y in zip(expected, actual, strict=True):
        np.testing.assert_array_equal(x, y)
    assert np.max(np.abs(opaque - finite)) > 1e-4
    assert np.all((finite >= 0) & (finite <= 1))
    thick = priority.encode(s, c, min_fraction=0.03, effective_depth=1.0e15)[1]
    np.testing.assert_allclose(thick, opaque, rtol=0, atol=1e-10)
    with pytest.raises(ValueError, match="depth"):
        priority.encode(s, c, effective_depth=np.inf)


def test_escape_flux_and_stranded_inventory() -> None:
    """Measure outgoing yield independently of clipping the terminal proposal."""
    c = np.ones((8,) * 3)
    for s, expected in ((c * 0.2, 0.0), (c * 1.125, 0.125)):
        ledger = {}
        _, x = priority.encode(s, c, ledger=ledger)
        assert ledger["exit_per_H"] == pytest.approx(expected, abs=1e-12)
        assert ledger["raw_defect_per_H"] == pytest.approx(0.0, abs=1e-12)
        assert np.allclose(x, np.maximum(0, 1 - s))
    s, c = _inputs(196)
    ledger = {}
    _, x = priority.encode(s, c, ledger=ledger)
    assert 0 <= ledger["exit_per_H"] <= s.sum() / c.sum()
    defect = (s.sum() - np.sum(c * (1 - x))) / c.sum() - ledger["exit_per_H"]
    assert ledger["raw_defect_per_H"] == pytest.approx(defect, abs=2e-15, rel=0)


@pytest.mark.parametrize("directions", [96, 384])
def test_chord_geometry_and_limits(directions: int) -> None:
    """The donor and prefix chords telescope to the ray's exit distance."""
    starts, _, _, _, depth = priority._geometry(16, directions)
    dirs, _ = priority.quadrature(directions)
    expected = np.min(np.where(dirs < 0, 64.5, 63.5) / np.abs(dirs), axis=1)
    k = priority.OPACITY_PREFACTOR * 7.5**2 * 2
    observed = depth[:directions] + np.add.reduceat(depth[directions:], starts[:-1])
    np.testing.assert_allclose(observed / k, expected, rtol=1e-12)
    s, c = _inputs(882)
    with pytest.raises(ValueError, match="depth"):
        priority.encode(s, c, chord_weighted=True)
    opts = {"effective_depth": 110.0, "directions": directions}
    reference, constant = priority.encode(s, c, **opts)
    actual, x = priority.encode(s, c, chord_weighted=True, **opts)
    for a, b in zip(reference, actual, strict=True):
        np.testing.assert_array_equal(a, b)
    assert np.max(np.abs(x - constant)) > 1e-5
