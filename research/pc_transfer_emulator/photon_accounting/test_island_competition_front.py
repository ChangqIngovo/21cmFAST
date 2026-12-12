"""Numerical tests of the face classifier and its spectral projection."""

import json

import numpy as np
import pytest

from . import island_aperture as aperture
from . import island_competition_front as front
from . import island_geometry_model as geometry
from . import island_learned_inventory as inventory


def test_derivative_includes_both_members_of_opposite_pairs():
    """Compare each parameter gradient against a two-sided directional derivative."""
    rng = np.random.default_rng(101)
    points = rng.standard_normal((12, 18))
    faces = rng.standard_normal((12, 6, 34))
    params = [p.astype(float) for p in front._parameters(rng, 34, 18)]
    _, state = front._forward(params, points, faces, training=True)
    residual = rng.standard_normal(len(points))
    gradients = front._backward(params, state, residual)
    eps = 1e-6
    for p, gradient in zip(params, gradients, strict=True):
        direction = rng.standard_normal(p.shape)
        initial = p.copy()
        p[:] = initial + eps * direction
        pos = front._forward(params, points, faces)
        p[:] = initial - eps * direction
        neg = front._forward(params, points, faces)
        p[:] = initial
        measured = (pos - neg) @ residual / (2 * eps)
        np.testing.assert_allclose(np.sum(direction * gradient), measured, atol=1e-8)


def test_spectral_step_conserves_hydrogen_and_avoids_threshold_crossings():
    """Damp a known low-k excess without changing the high-neutral topology."""
    mode = np.cos(np.arange(8) * np.pi / 4)[:, None, None]
    c = np.ones((8, 8, 8))
    upper = c.copy()
    target = 0.42 * c + 0.17 * mode
    field = 0.42 * c + 0.22 * mode
    fixed = [0, np.nextafter(0.9, 0), 0.9, np.nextafter(0.9, 1), 1]
    target[0, 0, :5] = field[0, 0, :5] = fixed
    target[4, 0, :5] = field[4, 0, :5] = fixed[::-1]
    upper[0, 0, 0] = 0
    assert abs(field.mean() - target.mean()) < 1e-14
    adjusted = front.restore_power(target, field, upper, c)

    def difference(y):
        mask, bins, multi = front._shells(8, True)

        def power(x):
            f = np.fft.rfftn(x)[mask]
            return np.bincount(bins, weights=multi * abs(f) ** 2)

        return np.linalg.norm(power(y) - power(target))

    assert difference(adjusted) < difference(field)
    assert abs(adjusted.mean() - field.mean()) < 1e-14
    assert np.all((adjusted >= 0) & (adjusted <= upper))
    np.testing.assert_array_equal(adjusted > 0.9, field > 0.9)
    np.testing.assert_array_equal(
        front.restore_power(target, field, upper, c, strength=0), field
    )
    with pytest.raises(ValueError, match="strength"):
        front.restore_power(target, field, upper, c, strength=-1)


def test_periodic_symmetry_and_mass_across_inference_chunks(monkeypatch):
    """Rotations, reflections and translations commute with a nonzero correction."""
    rng = np.random.default_rng(705)
    c = np.exp(rng.normal(scale=0.35, size=(8, 8, 8)))
    s = 0.04 * rng.uniform(size=c.shape) * c
    upper = 1 - s / c
    upper[1, 0, 0] = 0.0
    mass = 0.37
    logits = rng.normal(scale=3.5, size=c.shape)

    def proposal():
        shift = 0.3 * rng.normal(size=c.shape)
        return front.decoder._capped_odds(logits + shift, upper, c, mass)

    raw, before, after = (proposal() for _ in range(3))
    head = {
        "schema": front.SCHEMA,
        "mu": [0] * 18,
        "su": [1] * 18,
        "mv": [0] * 34,
        "sv": [1] * 34,
        "weights": [
            [p.tolist() for p in front._parameters(rng, 34, 18)] for _ in range(3)
        ],
    }
    result = front.apply(head, s, c, raw, upper, mass, before, after, redshift=6.5)
    assert np.max(abs(result - raw)) > 1e-5
    assert np.all((result >= 0) & (result <= upper))
    assert abs(np.average(result, weights=c) - mass) < 1e-14

    def move(a):
        return np.roll(a.transpose(2, 0, 1)[::-1], (1, -2, 3), (0, 1, 2))

    monkeypatch.setattr(front, "_CHUNK", 17)
    rotated = front.apply(
        head,
        move(s),
        move(c),
        move(raw),
        move(upper),
        mass,
        move(before),
        move(after),
        redshift=6.5,
    )
    np.testing.assert_allclose(rotated, move(result), atol=2e-7, rtol=0)
    np.testing.assert_array_equal(
        front.apply(head, s, c, 0 * raw, upper, 0, before, after, redshift=6.5), 0
    )


def test_registered_groups_fit_deterministically(monkeypatch):
    """Fit from source-only proposals with a disjoint spectral calibration seed."""
    c = np.ones((6,) * 3)
    s = c * 0.02
    raw = np.linspace(0.78, 0.96, c.size).reshape(c.shape)
    target = np.roll(raw, 1, axis=1)
    proposal_calls = []

    def component(_model, source, capacity, mass, **_geometry):
        np.testing.assert_array_equal(source, s)
        np.testing.assert_array_equal(capacity, c)
        assert mass == raw.mean()
        proposal_calls.append(True)
        return raw, c, (raw, raw), None

    monkeypatch.setattr(inventory, "curve", lambda *a, **kw: (None, None, None))
    monkeypatch.setattr(inventory, "_mass_at", lambda *a, **kw: (raw.mean(), 0))
    monkeypatch.setattr(geometry, "_components", component)
    monkeypatch.setattr(aperture, "apply", lambda h, s, c, r, *a, **kw: r)
    parent = geometry.base.package_model({}, {})
    payload = {
        "schema": front.decoder.SCHEMA,
        "parent": parent,
        "spectral_training_seeds": [19],
        "geometry": {"fields": [{}, {}], "response_inventory": {}, "aperture": {}},
    }
    model = dict(payload, sha256=geometry.base._digest(payload))
    row = {
        "seed": 23,
        "s": s,
        "c": c,
        "redshift": 6.5,
        "box_len": 12.0,
        "periods": 8,
        "stages": [32],
        "xhi_stages": [target],
    }
    result = front.fit(model, [[row]], training_seeds=[23], epochs=1)
    assert result["training_seeds"] == [23]
    assert result["parent_sha256"] == model["sha256"]
    assert json.loads(json.dumps(result, allow_nan=False)) == front.fit(
        model, [[row]], training_seeds=[23], epochs=1
    )
    assert len(proposal_calls) == 2
    with pytest.raises(ValueError, match="Unregistered"):
        front.fit(model, [[row]], training_seeds=[25])
    with pytest.raises(ValueError, match="overlaps"):
        front.fit(model, [[row]], training_seeds=[19, 23])
