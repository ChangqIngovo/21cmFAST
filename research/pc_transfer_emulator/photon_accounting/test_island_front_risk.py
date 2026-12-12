"""Tests for detached neutral cells and the periodic, fixed-mass correction."""

import numpy as np
import pytest

from . import island_front_risk as risk
from .island_front_model import _capped_odds


def test_support_counts_wrapped_faces_and_distinguishes_a_narrow_link():
    """The opposite box faces are contiguous for neutral island labelling."""
    center = (0, 2, 2)
    x = np.zeros((5, 5, 5))
    x[center] = 0.904
    isolated, peak, link = risk._support(x)
    assert isolated[center] > 0.99
    assert peak[center] > 0.99
    assert link[center] < 0.01
    x[-1, 2, 2] = x[1, 2, 2] = 0.99
    isolated, peak, link = risk._support(x)
    assert isolated[center] < 0.01
    assert peak[center] < 0.05
    assert link[center] > 0.95
    x[0, 2, -2] = 0.99
    assert risk._support(x)[2][center] < 0.05


def test_front_risk_equivariant_while_preserving_local_bound_and_total_mass():
    """All three CNN proposals use the same mass and native upper bound."""
    rng = np.random.default_rng(157486)
    c = np.exp(rng.normal(scale=0.3, size=(7,) * 3))
    upper = rng.uniform(0.94, 1.0, c.shape)
    upper[0, 0, 0] = 0
    logits = rng.normal(0, 3.5, c.shape)
    mass = 0.31

    def member():
        return _capped_odds(logits + 0.25 * rng.normal(size=c.shape), upper, c, mass)

    before, after, anchor = member(), member(), member()
    raw = (before + after) / 2
    fields = (raw, upper, c, before, after, anchor)

    def run(op):
        x, cap, weight, first, second, prior = map(op, fields)
        return risk.apply(
            risk.configuration(), x, cap, weight, mass, first, second, prior
        )

    def transform(cube):
        return np.roll(cube.swapaxes(0, 1)[::-1], (-3, 2, 1), axis=(0, 1, 2))

    result = run(np.copy)
    assert np.max(abs(result - raw)) > 1e-4
    assert np.all((result >= 0) & (result <= upper))
    assert abs(np.average(result, weights=c) - mass) < 1e-13
    np.testing.assert_allclose(run(transform), transform(result), rtol=0, atol=2e-14)


def test_front_risk_endpoints_and_rejected_inputs():
    """Never introduce an artificial neutral floor at a saturated endpoint."""
    c = np.ones((4,) * 3)
    head = risk.configuration()
    for m in (0.0, 1.0):
        a = np.full_like(c, m)
        np.testing.assert_array_equal(risk.apply(head, a, c, c, m, a, a, a), a)
    with pytest.raises(ValueError, match="Unknown"):
        risk.apply({}, c, c, c, 1, c, c, c)
    with pytest.raises(ValueError, match="share one grid"):
        risk.apply(head, c, c, c, 1, c, c, c[0])


def test_large_parent_disagreement_damps_an_isolated_estimate():
    """A low parent prediction can reverse a spurious threshold crossing."""
    c = np.ones((5, 5, 5))
    center = (0, 2, 2)
    raw = np.full_like(c, 0.10)
    raw[center] = 0.912
    anchor = raw + 0.14 / (raw.size - 1)
    anchor[center] = raw[center] - 0.14
    mass = raw.mean()
    assert abs(anchor.mean() - mass) < 1e-15
    corrected = risk.apply(risk.configuration(), raw, c, c, mass, raw, raw, anchor)
    assert corrected[center] < 0.9
    assert abs(corrected.mean() - mass) < 1e-13
