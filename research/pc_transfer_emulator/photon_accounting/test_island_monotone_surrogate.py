"""Analytic monotonicity, local capacity and transfer across coeval geometries."""

import numpy as np
import pytest

from . import island_monotone_surrogate as model
from .island_pilot import _draw


def test_budget_and_pointwise_monotonicity():
    """Octaves in emitted flux preserve projection bounds, inventory and local order."""
    s, c = _draw(1295033862)
    level = np.linspace(-2, 1, c.size).reshape(c.shape)
    state = {
        "energy": 0.87,
        "pivot": 0.87,
        "anchor": s,
        "capacity": c,
        "redshift": 6.5,
        "box_len": 32.0,
        "budget": {"schema": model.budget._SCHEMA, "box_len": 32.0, "shape": [16] * 3},
        "response": {"surplus": [0.0, 0.5], "unused": [0.0, 0.0005], "slope": 0.001},
        "curve": np.stack(
            [np.zeros_like(c), np.clip(level, 0, 1), np.ones_like(c)]
        ).astype(np.float32),
    }
    previous = np.ones_like(c)
    for amplitude in (
        0.0,
        0.001,
        0.06,
        0.2,
        0.5,
        0.9,
        0.999999,
        1.0,
        1.000001,
        1.3,
        2.0,
        10.0,
    ):
        field, audit = model.from_prepared(state, amplitude)
        assert (field <= previous + 1.0e-11).all()
        cap = model.local_bound(s * amplitude, c, 6.5, 32.0)
        assert field.min() >= 0
        assert (field <= cap + 1.0e-12).all()
        assert audit["relative_photon_residual"] < 1.0e-9
        previous = field
    assert not previous.any()


def test_empty_source_and_precise_input_validation():
    """A source-free state stays neutral across geometries and preserves redshift."""
    settings = {
        "schema": model.SCHEMA,
        "pivot": 0.87,
        "box_len": 32.0,
        "shape": [16] * 3,
    }
    c = np.ones((8,) * 3)
    field, audit = model.predict(settings, 0 * c, c, redshift=9.0, box_len=16.0)
    assert field.min() == 1
    assert audit["relative_photon_residual"] == 0
    with pytest.raises(ValueError, match="grid spacing"):
        model.prepare(settings, 0 * c, c, redshift=6.5, box_len=32.0)
    with pytest.raises(ValueError, match="training seed"):
        model.fit([(4, c, c, None, None, c, c)], training_seeds=[1])


def test_real_angular_preparation_and_response():
    """Increasing native emission cannot produce a neutral island in a newly ionized cell."""
    z, box = 6.5, 16.0
    s, c = _draw(1295033862)
    c, s = c[:8, :8, :8].copy(), s[:8, :8, :8].copy()
    s *= 0.87 * c.mean() / s.mean()
    sample = model.transport.transport_features(s, c, directions=96)["xhi"]
    fitted = model.fit(
        [(3, s, c, None, None, sample, sample)],
        training_seeds=[3],
        directions=96,
        redshift=z,
        box_len=box,
    )
    prepared = model.prepare(fitted, s, c, redshift=z, box_len=box, threads=1)
    last = np.ones_like(c)
    for amp in (0.01, 0.71, 0.99, 1.0, 1.01, 1.7):
        field, audit = model.from_prepared(prepared, amp)
        assert np.all(field <= last + 1.0e-11)
        assert audit["relative_photon_residual"] <= 1.0e-11
        if amp == 1.0:
            assert np.abs(field - sample).mean() < 1.0e-5
        last = field
    native, _ = model.predict(fitted, 1.01 * s, c, redshift=z, box_len=box)
    from_cache, _ = model.from_prepared(prepared, 1.01)
    np.testing.assert_allclose(native, from_cache, atol=1.0e-10)
