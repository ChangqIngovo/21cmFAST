"""Tests of two-hop occupancy, symmetry, calibration and the hydrogen ledger."""

import numpy as np
import pytest

from . import island_topology7 as topology


def _sample():
    rng = np.random.default_rng(48992)
    shape = (8,) * 3
    c = rng.uniform(0.3, 1.8, shape)
    s = rng.uniform(0.01, 0.6, shape)
    upper = rng.uniform(0.95, 1, shape)
    upper[0] = 0
    base = upper * rng.uniform(0.6, 0.995, shape)
    x = np.roll(base, 1, 1)
    # Move the competition field by a small, mass-conserving amount.
    mass = np.average(base, weights=c)
    x = topology.decoder._project(0.91 * base + 0.09 * x, upper, c, mass)
    args = (s, c, x, upper, mass, base, 0.3 * base + 0.7 * x)
    head = {
        "schema": topology.SCHEMA,
        "recipe": "balanced",
        "mean": np.zeros(topology._WIDTH),
        "scale": np.ones(topology._WIDTH),
        "weights": rng.normal(0, 0.01, (topology._WIDTH + 1, 2)),
    }
    return head, args, base


def test_two_hops_cross_periodic_seam():
    """An extra cell two hops away resolves the singleton ambiguity."""
    v = np.zeros((8,) * 3)
    v[0, 2, 2] = 0.91
    v[-1, 2, 2] = 0.99
    w = np.full_like(v, 0.001)
    isolated, attached = topology._costs(v, w)
    assert isolated[0, 2, 2] < 1e-5
    assert attached[0, 2, 2] > 0.99999
    v[-2, 2, 2] = 0.99
    _, attached = topology._costs(v, w)
    assert attached[0, 2, 2] < 1e-5


@pytest.mark.parametrize("recipe", ["balanced", "recall"])
def test_conservative_and_cubic(recipe):
    """Spatial symmetries leave the readout and both mean constraints intact."""
    head, args, base = _sample()
    head["recipe"] = recipe
    field = topology.apply(head, *args, redshift=6.5, base=base)
    _, c, x, upper, mass, _, _ = args
    assert np.all((field >= 0) & (field <= upper))
    assert np.average(field, weights=c) == pytest.approx(mass, abs=1e-13, rel=0)
    assert field.mean() == pytest.approx(x.mean(), abs=1e-13, rel=0)
    assert np.max(abs(field - x)) > 1e-4

    def rotate(v):
        return np.roll(v.transpose(2, 0, 1)[::-1], 2, 1) if np.ndim(v) else v

    rotated = topology.apply(head, *map(rotate, args), redshift=6.5, base=rotate(base))
    np.testing.assert_allclose(rotated, rotate(field), atol=3e-14, rtol=0)


def test_rank_deficient_volume_constraint_and_limits():
    """Uniform density needs one budget constraint and saturated fields are fixed."""
    _, args, base = _sample()
    c = np.ones_like(base)
    assert np.isclose(
        topology._conserve(base, args[2], args[3], c, base.mean()).mean(),
        base.mean(),
        rtol=0,
        atol=2e-14,
    )
    head, args, base = _sample()
    head["scale"][0] = 0
    with pytest.raises(ValueError, match="parameters"):
        topology.apply(head, *args, redshift=6.5, base=base)
    head["scale"][0] = 1
    zero = np.zeros_like(base)
    assert (
        topology.apply(
            head, zero, c, zero, zero, 0, zero, zero, redshift=6.5, base=zero
        )
        is zero
    )


def test_heteroscedastic_calibration():
    """An informative indicator learns the sign of a width difference."""
    rng = np.random.default_rng(4503)
    features = np.zeros((4000, topology._WIDTH))
    features[:2000, 0] = 1
    x = rng.uniform(0.86, 0.94, len(features))
    sig = np.where(features[:, 0] > 0, 0.018, 0.004)
    y = x + sig * rng.standard_normal(x.shape)
    head = topology._fit(features, x, y, "balanced")
    _, _, weights = topology._parameters(head)
    assert weights[1, 1] > 0.4
    assert head["samples"] == len(x)
