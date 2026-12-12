"""Regression tests for scalar calibration from the shared activation features."""

import json

import numpy as np
import pytest

from . import island_conditional_inventory as prior
from . import island_exposure_inventory as activation
from . import island_learned_inventory as base
from .test_island_competition_inventory import _SEEDS, _case, _field

_GEO = {"redshift": 6.5, "box_len": 16.0, "periods": 8}


def _example(seed, e, residual):
    row = _case(seed, e, residual)
    return {**row, **_GEO, **{k: np.tile(row[k], (2, 2, 2)) for k in ("s", "c", "xhi")}}


@pytest.fixture(scope="module")
def activation_model():
    """Fit interleaved exposures and retain the original conditional control."""
    data = [
        _example(seed, e, t)
        for e, t in ((0.84, 1e-5), (0.98, 0.002), (1.005, 0.005), (1.03, 0))
        for seed in _SEEDS
    ]
    parent = prior.fit(
        data, training_seeds=_SEEDS, field_model=_field(5), directions=1536
    )
    field = _field(11)
    count = []

    def profiles(s, c, fields):
        count.append(1)
        t = np.zeros_like(c)
        b = np.zeros((*t.shape, 6, 141, 5))
        return activation._profile(s, c, fields, (t, b))

    head = activation.fit(
        parent,
        iter(data),
        training_seeds=_SEEDS,
        field_model=field,
        _profile_fn=profiles,
    )
    assert len(count) == len(_SEEDS)
    assert "activation" not in parent
    assert "competition" not in head
    return data, parent, field, json.loads(json.dumps(head, allow_nan=False))


def test_ledger_on_cached_exposure(activation_model, monkeypatch):
    """A shared activation call must suffice for the complete response."""
    _, parent, _, model = activation_model
    row = _example(41, 1.006, 0.001)
    s, c = row["s"], row["c"]
    exposure = np.zeros_like(c), np.zeros((*c.shape, 6, 141, 5))
    calls = []

    def encode(p, d):
        np.testing.assert_array_equal(p, s / c.mean())
        np.testing.assert_array_equal(d, c / c.mean())
        calls.append(1)
        return exposure

    monkeypatch.setattr(activation.encoder, "encode", encode)
    x, y, e = base.curve(model, s, c, **_GEO)
    xx, yy, _ = base.curve(model, 0.97 * s, c, exposure=exposure, **_GEO)
    assert len(calls) == 1
    np.testing.assert_array_equal(x, xx)
    np.testing.assert_allclose(y, yy, rtol=0, atol=1e-12)
    assert np.all(np.diff(x - y) >= -1e-14)
    assert np.all(np.diff(y) >= -1e-14)
    mass, reserve = base._mass_at(model, s, c, x, y, e, **_GEO)
    assert mass == pytest.approx(1 - e + reserve, abs=1e-14)
    assert base.predict_mass(model, s * 0, c, **_GEO) == (1.0, 0.0)
    other = {**_GEO, "redshift": 7.0}
    assert base.predict_mass(model, s, c, **other) == base.predict_mass(
        parent, s, c, **other
    )
    assert len(calls) == 1


def test_invalid_exposure_and_training_input(activation_model):
    """Only authenticated full-dose geometry splits can train a scalar fit."""
    data, parent, field, model = activation_model
    opts = {"training_seeds": _SEEDS, "field_model": field}
    assert activation.fit(parent, [dict(r, doses=31) for r in data], **opts) is parent
    with pytest.raises(ValueError, match="1536"):
        activation.fit(parent, data, directions=384, **opts)
    with pytest.raises(ValueError, match="outside training_seeds"):
        activation.fit(parent, [_example(41, 0.9, 0.001)], **opts)
    with pytest.raises(ValueError, match="original conditional"):
        activation.fit(model, data, **opts)
    s, c = data[0]["s"], data[0]["c"]
    with pytest.raises(ValueError, match="Invalid scalar"):
        activation.curve(model, s, c, exposure=(s, c), **_GEO)
    invalid = {**model, "activation": {**model["activation"], "schema": "invalid"}}
    with pytest.raises(ValueError, match="Unsupported activation"):
        base.curve(invalid, s, c, **_GEO)


def test_limit_without_remaining_gas():
    """A fully depleted response still has finite inverse coordinates."""
    raw = np.maximum(activation._KNOTS - 1, 0)
    vals = activation._anchor(raw, np.linspace(-2, 2, 101))
    assert np.all(np.isfinite(vals))
    assert np.all(vals > 0)
