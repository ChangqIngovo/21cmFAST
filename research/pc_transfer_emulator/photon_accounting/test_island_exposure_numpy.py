"""Independent checks for the portable exposure readout and its deployment."""

import json

import numpy as np
import pytest
from scipy.special import expit

from . import island_exposure as exposure
from . import island_exposure_numpy as training


def _row(seed=3388):
    rng = np.random.default_rng(seed)
    shape = (8,) * 3
    d = rng.lognormal(0, 0.25, shape)
    d /= d.mean()
    p = 0.22 * d
    x = np.full(shape, 0.52)
    t = rng.uniform(0.85, 1.15, shape)
    blocks = np.zeros((6, *shape, 5))
    blocks[0, ..., 0] = 0.26 * d
    f, g, u = exposure.features(p, d, t, blocks, x, 6.5)
    contrast = np.tanh(12 * (1 - t))
    y = x + 0.04 * (contrast - np.average(contrast, weights=d))
    return f, x, g, u, d, y


def test_gradient():
    """Check the full weighted loss with an independently evaluated forward pass."""
    rng = np.random.default_rng(177)
    f = rng.normal(size=(90, 66))
    weights = [a.astype(float) for a in training._initial(rng, 8)]
    direction = [rng.normal(size=a.shape) for a in weights]
    ref = rng.uniform(0.15, 0.95, len(f))
    scale = 0.006 + 0.044 * np.sqrt(4 * ref * (1 - ref))
    y = ref + rng.uniform(-0.03, 0.03, len(f))
    emphasis = 1 + np.exp(-(((y - 0.9) / 0.08) ** 2))
    labels = np.column_stack((ref, scale, y, emphasis))
    grad = training._gradient(weights, f, labels)

    def loss(h):
        ws = [a + h * v for a, v in zip(weights, direction, strict=True)]
        r = f
        for k in (0, 2):
            a = r @ ws[k] + ws[k + 1]
            r = a * expit(a)
        delta = ref + scale * (r @ ws[4] + ws[5]).ravel() - y
        return np.mean(emphasis * np.sqrt(delta * delta + 0.0025**2))

    expected = (loss(1e-6) - loss(-1e-6)) / 2e-6
    actual = sum(np.sum(g * v) for g, v in zip(grad, direction, strict=True))
    np.testing.assert_allclose(actual, expected, atol=1.0e-9)


def test_fit_and_project():
    """Export JSON parameters and recover an onset residual on a separate field."""
    train = [(f, *(a.ravel() for a in fields)) for f, *fields in (_row(33), _row(44))]
    head = training.fit(train, width=16, steps=150)
    assert head == training.fit(train, width=16, steps=150)
    loaded = json.loads(json.dumps(head, allow_nan=False))
    f, x, g, u, d, y = _row(55)
    mass = np.average(x, weights=d)
    fitted = exposure.correct(loaded, f, x, g, u, d, mass)
    assert np.all((fitted >= 0) & (fitted <= u))
    assert np.average(fitted, weights=d) == pytest.approx(mass, abs=1.0e-13)
    assert np.abs(y - fitted).mean() < 0.3 * np.abs(y - x).mean()


def test_first_adamw_step():
    """Check the bias corrections, decoupled decay and initial learning rate."""
    rows = [_row(11), _row(22)]
    _, _, f, loss = training._data(rows, 1.0, 1.0)
    rng = np.random.default_rng(71250)
    weights = training._initial(rng, 12)
    sample = rng.integers(len(f), size=512)
    grad = training._gradient(weights, f[sample], loss[sample])
    head = training.fit(rows, width=12, steps=1)
    for p, g, fitted in zip(weights, grad, head["weights"], strict=True):
        expected = (1 - 0.01 * 0.0025) * p - 0.0025 * g / (np.abs(g) + 1.0e-8)
        np.testing.assert_allclose(fitted, expected, atol=4.0e-8)


def test_rate_and_smoothing():
    """Both custom parameters change training independently of the seed."""
    rows = [_row(32)]
    baseline = training.fit(rows, steps=5)
    assert baseline == training.fit(rows, steps=5, rate=0.0025, smooth=0.0025)
    assert baseline != training.fit(rows, steps=5, rate=0.0018)
    assert baseline != training.fit(rows, steps=5, smooth=0.001)
    for key in ("rate", "smooth"):
        for bad in (0, -0.1, np.inf, np.nan):
            with pytest.raises(ValueError, match="parameters"):
                training.fit(rows, steps=1, **{key: bad})


def test_normalization_and_active_filter():
    """Normalize over every supplied feature and draw labels only from active cells."""
    f, x, g, u, d, y = _row()
    x[0] = 0
    g[0] = 0
    u[1] = 0
    f[0, 0] = 1.5
    rows = [(f, x, g, u, d, y)]
    center, std, inputs, loss = training._data(rows, 0.8, 1.5)
    np.testing.assert_allclose(center, f.mean(0, dtype=float))
    np.testing.assert_allclose(
        std, np.maximum(0.02, f.std(0, dtype=float)), atol=1.0e-12
    )
    assert len(inputs) == len(loss) == 6 * 8 * 8
    np.testing.assert_allclose(loss[:, 0], (0.2 * x + 0.8 * g)[2:].ravel(), atol=1.0e-7)
    np.testing.assert_allclose(
        loss[:, 3],
        1 + 1.5 * np.exp(-(((y[2:].ravel() - 0.9) / 0.08) ** 2)),
        atol=1.0e-6,
    )
    first = training.fit(rows, steps=3)
    y[:2] = 0.99
    assert first == training.fit(rows, steps=3)


def test_invalid_data():
    """Reject malformed arrays, degenerate batches and invalid hyperparameters."""
    f, x, g, u, d, y = _row()
    with pytest.raises(ValueError, match="66 finite features"):
        training.fit([(f[:, :-1], x, g, u, d, y)], steps=1)
    with pytest.raises(ValueError, match="66 finite features"):
        training.fit([(f, x, g, u, d, y[1:])], steps=1)
    with pytest.raises(ValueError, match="active"):
        training.fit([(f, x, g, 0 * u, d, y)], steps=1)
    with pytest.raises(ValueError, match="parameters"):
        training.fit([(f, x, g, u, d, y)], steps=0)
