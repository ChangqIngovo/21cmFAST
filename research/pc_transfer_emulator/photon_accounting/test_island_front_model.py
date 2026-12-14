"""Verify the bounded odds projection and prediction on native periodic inputs."""

import json

import numpy as np
import pytest
from scipy.special import logit

from . import island_front_model as front


def test_capped_odds_near_upper_limit() -> None:
    """Preserve the mass and local bounds near the last representable bin."""
    rng = np.random.default_rng(8302)
    capacity = rng.uniform(0.3, 2, 4096)
    upper = rng.uniform(0.8, 1.0, capacity.size)
    logits = rng.uniform(-25, 25, capacity.size)
    limit = np.average(upper, weights=capacity)
    for deficit in (np.spacing(limit), 1e-13, 1e-9, 1e-6):
        target = limit - deficit
        x = front._capped_odds(logits, upper, capacity, target)
        assert ((x >= 0) & (x <= upper)).all()
        np.testing.assert_allclose(
            np.average(x, weights=capacity), target, atol=1e-15, rtol=0.0
        )


def test_bounded_odds_mass_and_sensitivity() -> None:
    """A fixed odds shift keeps extremes less sensitive than the transition."""
    p = np.array([0.02, 0.5, 0.98, 0.6])
    c = np.array([1.0, 2.0, 3.0, 0.8])
    u = np.array([1.0, 1.0, 1.0, 0.0])
    z = logit(p)
    target = np.average(u * p, weights=c) - 0.04
    x = front._capped_odds(z, u, c, target)
    assert np.average(x, weights=c) == pytest.approx(target, abs=1e-14)
    assert np.all((x >= 0) & (x <= u))
    h = logit(x[:3]) - z[:3]
    np.testing.assert_allclose(h, np.full(3, h[0]))
    assert abs(x[1] - p[1]) > max(abs(x[i] - p[i]) for i in (0, 2))
    np.testing.assert_array_equal(front._capped_odds(z, u, c, 0.0), np.zeros(4))
    np.testing.assert_array_equal(front._capped_odds(z, u, c, 1.0), u)


def test_front_fit_and_native_forecast() -> None:
    """Fit uses allowed seeds and its bounded prediction commutes with a periodic shift."""
    rng = np.random.default_rng(3104)
    c = rng.uniform(0.6, 1.4, (16, 16, 16))
    s = c * np.where(rng.random(c.shape) < 0.25, 3.3, 0.02)
    u = front.local_bound(s, c, 6.5, 32.0)
    floor = max(0.0, 1.0 - np.sum(s) / np.sum(c))
    ceiling = np.average(u, weights=c)
    p = front._capped_odds(2.0 * np.log(c), u, c, 0.5 * (floor + ceiling))
    reserve = np.sum(s) - np.sum(c * (1 - p))
    ref = front._capped_odds(2.3 * np.log(c), u, c, floor + 0.2 * (ceiling - floor))
    row = (19, s, c, p, reserve, ref, ref)
    with pytest.raises(ValueError, match="outside"):
        front.fit([row], box_len=32.0, training_seeds=(20,))
    model = json.loads(json.dumps(front.fit([row], box_len=32.0, training_seeds=(19,))))
    x, audit = front.predict(model, s, c, p, reserve, box_len=32.0)
    assert model["training_seeds"] == [19]
    assert np.all((x >= 0) & (x <= u))
    assert audit["relative_photon_residual"] < 1e-12
    rolled = [np.roll(a, 2, axis=1) for a in (s, c, p)]
    y, _ = front.predict(model, *rolled, reserve, box_len=32.0)
    np.testing.assert_allclose(y, np.roll(x, 2, axis=1), atol=2e-13)
    empty, _ = front.predict(
        model, np.zeros_like(s), c, np.ones_like(p), 0, box_len=32.0
    )
    np.testing.assert_array_equal(empty, np.ones_like(p))
