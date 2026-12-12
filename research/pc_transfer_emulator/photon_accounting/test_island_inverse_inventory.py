"""Validate the inverse inventory and compare its input domain to competition."""

import json

import numpy as np
import pytest

from . import island_conditional_inventory as prior
from . import island_inverse_inventory as inverse
from . import island_learned_inventory as base
from .test_island_competition_inventory import _GEO, _SEEDS, _case, _field


@pytest.fixture(scope="module")
def example():
    """Interleave energy levels of distinct source patterns deliberately."""
    training = [
        _case(seed, e, t)
        for e, t in ((0.84, 1e-5), (0.98, 0.002), (1.005, 0.005), (1.03, 0))
        for seed in _SEEDS
    ]
    parent = prior.fit(
        training, training_seeds=_SEEDS, field_model=_field(5), directions=1536
    )
    field = _field(11)
    model = inverse.fit(
        parent, iter(training), training_seeds=_SEEDS, field_model=field
    )
    assert "competition" not in model
    assert "inverse" not in parent
    assert model["inverse"]["schema"] == inverse.SCHEMA
    return training, parent, field, json.loads(json.dumps(model, allow_nan=False))


def test_transform_preserves_tiny_positive_tails():
    """Recover the two components before budget subtraction can erase the tail."""
    energy = np.array([0.94, 1.0, 1.01, 1.02])
    tail = np.array([3e-6, 0.005, 1e-9, 1e-16])
    x, y = inverse._encode(energy, tail)
    m = ((np.exp(y) - x * inverse._SCALE) / 2) ** (1 / inverse._EXPONENT)
    r = ((np.exp(y) + x * inverse._SCALE) / 2) ** (1 / inverse._EXPONENT)
    np.testing.assert_allclose(np.minimum(m, r), tail, rtol=1e-12, atol=0)
    np.testing.assert_allclose(r - m, energy - 1, rtol=1e-12, atol=1e-15)


def test_inverse_curve_order_and_support(example):
    """Reconstruct a common photon ledger over every source amplitude."""
    _, prior_model, _, model = example
    row = _case(47, 1.01, 0.002)
    s, c = row["s"], row["c"]
    x, y, e = base.curve(model, s, c, **_GEO)
    xx, yy, _ = inverse.curve(model, s * 0.98, c, **_GEO)
    np.testing.assert_array_equal(x, xx)
    np.testing.assert_allclose(y, yy, atol=1e-12, rtol=0)
    assert min(np.diff(y)) >= -1e-14
    assert min(np.diff(x - y)) >= -1e-14
    assert np.all(y >= np.maximum(0, x - 1) - 1e-14)
    assert np.all(y <= x)
    mass, reserve = base.predict_mass(model, s, c, **_GEO)
    assert mass == pytest.approx(1 - e + reserve, rel=0, abs=1e-14)
    assert base.predict_mass(model, 0 * s, c, **_GEO) == (1.0, 0.0)
    assert base.predict_mass(model, 1.1 * s, c, **_GEO)[0] == 0
    other = {**_GEO, "redshift": 7.0}
    assert base.predict_mass(model, s, c, **other) == base.predict_mass(
        prior_model, s, c, **other
    )


def test_unsupported_training_and_wrong_checkpoint(example):
    """Reject mixed training domains or incompatible input coordinates."""
    rows, parent, field, model = example
    kwargs = {"training_seeds": _SEEDS, "field_model": field}
    assert inverse.fit(parent, [{**r, "doses": 31} for r in rows], **kwargs) is parent
    assert (
        inverse.fit(parent, [{**r, "directions": 384} for r in rows], **kwargs)
        is parent
    )
    with pytest.raises(ValueError, match="outside training_seeds"):
        inverse.fit(parent, [_case(47, 0.94, 0.001)], **kwargs)
    with pytest.raises(ValueError, match="original conditional"):
        inverse.fit(model, rows, **kwargs)
    head = next(iter(model["inverse"]["heads"].values()))
    with pytest.raises(ValueError, match="not aligned"):
        inverse._fit_head(head, [(0.89, 0.04)])
    invalid = {**model, "inverse": {**model["inverse"], "schema": "invalid"}}
    with pytest.raises(ValueError, match="Unsupported inverse"):
        base.curve(invalid, rows[0]["s"], rows[0]["c"], **_GEO)
