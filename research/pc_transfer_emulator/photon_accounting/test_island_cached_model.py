"""Tests for positive inventory, angular convolution and soft singleton training."""

from dataclasses import replace

import numpy as np
import pytest
from scipy.special import expit

from . import island_cached_model as model
from . import island_star_loss as star
from . import island_static_model as network


def _field() -> network.Field:
    rng = np.random.default_rng(23)
    base = rng.uniform(0.8, 1, (8,) * 3)
    features = np.zeros((base.size, network.COLUMNS), dtype="f")
    return network.Field(
        features,
        np.arange(base.size),
        base,
        np.ones_like(base),
        np.ones_like(base),
        0.11,
        0.01,
        np.zeros(1),
    )


def test_inventory() -> None:
    """Fit the known power-law response after subtracting the unavoidable floor."""
    points = [(0.9, 0.02, 0.04), (1.1, 0.12, 0.14)]
    fit = model.fit_inventory(points, alpha=1.0)
    for e, r, t in points:
        assert model.inventory(fit, e, r) == pytest.approx(t)
    assert model.inventory(fit, 0, 0) == 0
    assert 0.2 - 1e-15 <= model.inventory(fit, 1.2, 0) <= 1.2
    for invalid in ([], [(0.5, -1, 0)], [(0, 0, np.nan)]):
        with pytest.raises(ValueError, match="Invalid reserve"):
            model.fit_inventory(invalid)


def test_singleton_derivative() -> None:
    """Compare the joint derivative with finite differences, including the faces."""
    truth = np.array([True, False, False])
    x = np.random.default_rng(14).uniform(0.87, 0.93, (3, 7))

    def loss(a: np.ndarray) -> float:
        p = expit((a - 0.9) / 0.015)
        q = p[:, 0] * np.prod(1 - p[:, 1:], axis=1)
        return -0.015 * np.log(np.where(truth, q, 1 - q)).mean()

    analytic = star._derivative(x, truth, 0.015)
    for k in np.ndindex(x.shape):
        shift = np.zeros_like(x)
        shift[k] = 1e-6
        measured = (loss(x + shift) - loss(x - shift)) / 2e-6
        assert analytic[k] == pytest.approx(measured, abs=1e-9)


def test_wrap_and_omitted_faces() -> None:
    """A face across a periodic boundary disqualifies a singleton."""
    f = _field()
    ids = np.array([0, 7])
    f = replace(f, ids=ids, base=np.zeros_like(f.base), features=f.features[ids])
    y = np.zeros_like(f.base)
    y.ravel()[ids] = 0.94
    sample = star.sampler([(f, y)], weight=1, batch=3)
    ix, derivative = sample(np.random.default_rng(3))
    assert len(ix) == 6
    assert np.all(ix[::2] + ix[1::2] == 1)
    g = derivative(np.full(len(ix), 0.9))
    assert (g[::2] > 0).all()
    assert (g[1::2] < 0).all()
    assert star.sampler([(f, y * 0)], weight=1) is None


def test_angular_features_and_projection() -> None:
    """Constant fields cancel in the angular difference and the ledger closes."""
    f = _field()
    s = np.full_like(f.base, 0.11)
    c = np.ones_like(s)
    full = model.augment(f, s, c)
    assert full.features.shape == (s.size, model.COLUMNS)
    for i in (41, 48):
        np.testing.assert_allclose(full.features[:, i : i + 2], 0, atol=1e-6)
    h = model.fit([(full, full.base)], steps=3)
    again = model.fit([(full, full.base)], steps=3)
    assert again == h
    results = model.predict_all(h, full)
    assert set(results) == set(model.MODES)
    assert results["guarded"][1]["spectral_guard"]["max_relative_change"] <= 0.015
    for x, audit in results.values():
        assert np.all((x >= 0) & (x <= f.upper))
        assert audit["relative_photon_residual"] < 1e-12
