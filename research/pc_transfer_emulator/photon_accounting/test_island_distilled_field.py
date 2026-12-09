"""Validate periodic convolution, gradients and the hydrogen-mass constraint."""

import json

import numpy as np
import pytest

from . import island_distilled_field as cnn


@pytest.fixture
def native():
    """Supply a small native field and a fitted model."""
    rng = np.random.default_rng(27)
    capacity = np.exp(0.2 * rng.normal(size=(8, 8, 8)))
    source = rng.poisson(0.7, size=capacity.shape) * 0.8
    truth = np.maximum(0.0, 1.0 - source / capacity) * 0.7
    row = (103, source, capacity, truth, 6.5, 16.0, 8)
    model = cnn.fit([row], training_seeds=[103], steps=2)
    return source, capacity, model


def test_native_projection_and_periodic_symmetry(native):
    """Mass projection and cubic symmetries apply to the complete readout."""
    source, capacity, model = native
    options = {"redshift": 6.5, "box_len": 16.0, "target_mass": 0.3}
    pred = cnn.predict(json.loads(json.dumps(model)), source, capacity, **options)
    assert pred.min() >= 0
    assert pred.max() <= 1
    assert abs(np.average(pred, weights=capacity) - 0.3) < 1.0e-12

    def transform(x):
        return np.roll(np.flip(x.swapaxes(0, 2), axis=1), 3, axis=2)

    transformed = cnn.predict(model, transform(source), transform(capacity), **options)
    assert np.allclose(transform(pred), transformed, rtol=2.0e-5, atol=6.0e-6)


def test_native_limits_and_training_scope(native):
    """Source-free and extreme-mass limits honour the independent inventory."""
    s, c, model = native
    args = {"redshift": 6.5, "box_len": 16.0}
    assert np.all(cnn.predict(model, 0 * s, c, **args) == 1)
    assert np.all(cnn.predict(model, s, c, target_mass=0.0, **args) == 0)
    with pytest.raises(ValueError, match="locally attainable"):
        cnn.predict(model, s, c, target_mass=1.0, **args)
    with pytest.raises(ValueError, match="training realization"):
        cnn.fit([(34, s, c, s * 0, 6.5, 16.0, 8)], training_seeds=[103], steps=1)


def test_periodic_filter_adjoint():
    """Check a directional finite difference of the actual training objective."""
    rng = np.random.default_rng(51)
    cube = rng.normal(0, 0.3, (5, 5, 5, 6)).astype(np.float64)
    y = rng.uniform(size=cube.shape[:-1])
    ub = np.ones_like(y)
    w = [v.astype(np.float64) for v in cnn._weights(rng, 6)]
    gradient = cnn._gradients(cube, ub, y, w)
    importance = 1.0 + 1.5 * np.exp(-0.5 * ((y - 0.9) / 0.08) ** 2)

    def objective():
        z = cnn._forward(cube, w)
        delta = cnn.expit(z) - y
        return np.average(
            np.sqrt(delta**2 + 0.02**2) + 0.18 * (np.logaddexp(0.0, z) - y * z),
            weights=importance,
        )

    for layer in (0, 2, 4, 9, len(w) - 2):
        d = rng.normal(size=w[layer].shape)
        d /= np.linalg.norm(d)
        h = 0.0001
        w[layer] += h * d
        upper = objective()
        w[layer] -= 2 * h * d
        lower = objective()
        w[layer] += h * d
        np.testing.assert_allclose(
            (upper - lower) / (2 * h), np.sum(gradient[layer] * d), rtol=2e-4, atol=2e-7
        )
