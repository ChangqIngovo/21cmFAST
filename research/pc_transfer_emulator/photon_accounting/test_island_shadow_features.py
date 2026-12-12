"""Regression checks for the periodic native spatial correction."""

import json

import numpy as np
import pytest

from . import island_distilled_emulator as base
from . import island_latent_trajectory as trajectory
from . import island_shadow_features as shadow


def _inputs():
    rng = np.random.default_rng(901)
    c = np.exp(rng.normal(scale=0.34, size=(7, 7, 7)))
    s = np.where(rng.random(c.shape) > 0.75, 2.2 * rng.random(c.shape), 0)
    upper = trajectory.local_bound(s, c, 6.5, 14.0)
    return s, c, upper * rng.random(c.shape), upper


def test_periodic_cubic_equivariance_and_selected_rows():
    """Pool rotations, reflections and translations, including the periodic seam."""
    s, c, raw, upper = _inputs()
    x = shadow._features(s, c, raw, upper)
    assert x.shape == (c.size, 109)
    assert np.isfinite(x).all()

    def transformed(a):
        return np.roll(np.swapaxes(a, 0, 2)[::-1], (3, -2, 1), (0, 1, 2))

    expected = transformed(x.reshape((*c.shape, -1))).reshape(x.shape)
    rotated = shadow._features(*map(transformed, (s, c, raw, upper)))
    np.testing.assert_allclose(rotated, expected, rtol=2e-6, atol=2e-6)
    sel = np.array([0, 4, 23, 31, c.size - 1])
    np.testing.assert_array_equal(
        shadow._features(s * 8, c * 8, raw, upper, sel), x[sel]
    )


def test_training_exposure_uses_only_native_cnn_inputs(monkeypatch):
    """Use a distinct target to detect accidental target channels or future emission."""
    parent = base.package_model({"training_seeds": [4]}, {"training_seeds": [4]})
    s, c, raw, upper = _inputs()
    seen = []
    rows = {
        "seed": 17,
        "s": s,
        "c": c,
        "periods": 8,
        "redshift": 6.5,
        "box_len": 14,
        "stages": np.array([16, 32]),
        "xhi_stages": np.stack([0.88 * upper, 0.41 * upper]),
    }

    def propose(model, src, capacity, **kwargs):
        assert model is parent
        np.testing.assert_array_equal(capacity, c)
        seen.append(src)
        return raw, {}

    def fit_head(x, y, w, epochs):
        assert epochs == 1
        assert len(y) == len(w) == len(x)
        expected = []
        for dose, truth in zip(rows["stages"], rows["xhi_stages"], strict=True):
            src = s * (dose / 32)
            bound = trajectory.local_bound(src, c, 6.5, 14)
            inside = np.flatnonzero((bound > 0.005) & ((raw > 0.005) | (truth > 0.005)))
            expected.append(shadow._features(src, c, raw, bound)[inside])
        np.testing.assert_array_equal(x, np.concatenate(expected))
        return {
            "mean": [0] * x.shape[1],
            "scale": [1] * x.shape[1],
            "target_scale": 1,
            "weights": [np.linspace(-0.04, 0.04, x.shape[1])[:, None].tolist()],
            "bias": [[0.0]],
        }

    monkeypatch.setattr(base, "predict", propose)
    monkeypatch.setattr(trajectory, "_fit_model", fit_head)
    head = shadow.fit(parent, lambda: iter([rows]), training_seeds=[17], epochs=1)
    np.testing.assert_array_equal(seen, [s * 0.5, s])
    head = json.loads(json.dumps(head, allow_nan=False))
    assert head["training_seeds"] == [17]
    assert head["parent_sha256"] == parent["sha256"]
    mass = np.average(raw, weights=c)
    result = shadow.apply(head, s, c, raw, upper, mass)
    assert np.max(abs(raw - result)) > 1e-4
    assert np.all((result >= 0) & (result <= upper))
    assert abs(np.average(result, weights=c) - mass) < 1e-13
    np.testing.assert_array_equal(shadow.apply(head, s, c, raw, upper, 0), 0)
    ones = np.ones_like(c)
    np.testing.assert_array_equal(shadow.apply(head, s * 0, c, ones, ones, 1), ones)
    with pytest.raises(ValueError, match="Unregistered"):
        shadow.fit(parent, [rows], training_seeds=[8])
    with pytest.raises(ValueError, match="overlaps"):
        shadow.fit(parent, [{**rows, "seed": 4}], training_seeds=[4])
    with pytest.raises(ValueError, match="Invalid neutral"):
        shadow.fit(
            parent, [{**rows, "xhi_stages": [2 * upper, raw]}], training_seeds=[17]
        )
