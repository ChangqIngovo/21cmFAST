"""Regression checks for the local native-input neutral-field emulator."""

import json

import numpy as np
import pytest

from . import island_local_surrogate as local


@pytest.fixture(scope="module")
def small():
    """Train a compact two-stage model and serialize its fitted coefficients."""
    rng = np.random.default_rng(34122)
    capacity = rng.uniform(0.6, 1.4, (5, 5, 5))
    source = rng.lognormal(-0.8, 1.1, capacity.shape)
    upper = local.local_bound(source, capacity, 6.5, 10.0)
    target = upper * rng.uniform(0.02, 0.98, capacity.shape)
    record = (123, source, capacity, target, 6.5, 10.0, 8)
    model = local.fit(iter([record]), training_seeds={123}, epochs=2)
    return json.loads(json.dumps(model)), record


def test_native_input_projection_and_periodic_shift(small):
    """Both learned stages preserve the requested mass and periodic shifts."""
    model, (_, s, c, truth, z, box, periods) = small
    kwargs = {
        "redshift": z,
        "box_len": box,
        "periods": periods,
        "target_mass": np.average(truth, weights=c),
    }
    result = local.predict(model, s, c, **kwargs)
    upper = local.local_bound(s, c, z, box)
    assert np.isfinite(result).all()
    assert np.all((result >= 0) & (result <= upper))
    assert np.average(result, weights=c) == pytest.approx(
        kwargs["target_mass"], abs=1e-13
    )
    expected = np.roll(result, 2, axis=1)
    translated = local.predict(model, np.roll(s, 2, 1), np.roll(c, 2, 1), **kwargs)
    np.testing.assert_allclose(translated, expected, atol=5e-7)
    np.testing.assert_allclose(
        local.predict(model, 5 * s, 5 * c, **kwargs), result, atol=5e-7
    )


def test_endpoints_and_split(small):
    """Check exact endpoints, bounds and seed isolation."""
    model, rec = small
    kwargs = {"redshift": 6.5, "box_len": 10, "periods": 8}
    assert not local.predict(model, rec[1], rec[2], target_mass=0, **kwargs).any()
    blank = np.zeros_like(rec[1])
    assert np.all(local.predict(model, blank, rec[2], target_mass=1, **kwargs) == 1)
    with pytest.raises(ValueError, match="outside the training set"):
        local.fit([rec], training_seeds={999}, epochs=1)
    with pytest.raises(ValueError, match="bounds"):
        local.predict(model, rec[1], rec[2], target_mass=1, **kwargs)
