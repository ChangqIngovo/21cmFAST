"""Scientific checks for the native screened field and its differentiable shell loss."""

import json

import numpy as np
import pytest

from . import island_diffuse_fit as training
from . import island_diffuse_operator as operator
from . import island_distilled_emulator as baseline


def _field(n=6):
    rng = np.random.default_rng(197345)
    density = rng.uniform(0.65, 1.38, (n,) * 3)
    source = rng.gamma(0.35, size=density.shape)
    source *= 0.82 * density.sum() / source.sum()
    prior = np.clip(1.0 - source / density, 0, 1) * rng.uniform(
        0.05, 0.95, density.shape
    )
    x, upper, _ = operator._moments(source, density, prior, 6.5, 2 * n, 8)
    width = 4
    model = {
        "schema": "screened-moment-residual-v1",
        "seeds": [331],
        "mu": x.mean(0).tolist(),
        "sd": np.maximum(x.std(0), 0.1).tolist(),
        "w": rng.normal(0, 0.15, (x.shape[1], width)).tolist(),
        "b": rng.normal(0, 0.2, width).tolist(),
        "coef": rng.normal(0, 0.04, 1 + x.shape[1] + width).tolist(),
    }
    return source, density, prior, upper, model


def test_periodic_rotation_and_exact_field_inventory():
    """Screening preserves translation, cubic rotations, bounds and the assigned mass."""
    s, c, x, upper, m = _field()
    geometry = {"redshift": 6.5, "box_len": 12.0, "periods": 8}
    field = operator.correct(m, s, c, x, **geometry)
    assert np.all((field >= 0) & (field <= upper))
    assert np.average(field, weights=c) == pytest.approx(
        np.average(x, weights=c), abs=2e-14
    )
    for transform in (
        lambda a: np.roll(a, 2, axis=1),
        lambda a: np.rot90(a, axes=(1, 2)),
    ):
        other = operator.correct(
            m, transform(s), transform(c), transform(x), **geometry
        )
        np.testing.assert_allclose(other, transform(field), atol=4e-6, rtol=4e-6)
    assert not np.array_equal(x, field)


def test_shell_gradient_includes_mass_constraint():
    """Compare an independent finite difference to the projected spectral and spatial derivatives."""
    s, c, x, _, m = _field(4)
    truth = np.minimum(x + 0.015, 1.0)
    cases = training._spectral_cases(m, [(331, s, c, x, truth, 6.5, 8.0, 8)])
    weights = np.array(m["coef"])
    objective, gradient = training._objective(weights, cases, weights)
    direction = np.random.default_rng(411).normal(size=len(weights))
    direction /= np.linalg.norm(direction)
    epsilon = 0.002
    plus = training._objective(weights + epsilon * direction, cases, weights)[0]
    minus = training._objective(weights - epsilon * direction, cases, weights)[0]
    assert np.isfinite(objective)
    assert gradient @ direction == pytest.approx(
        (plus - minus) / (2 * epsilon), abs=1e-5, rel=0.015
    )


def test_fit_roundtrip_and_manifest_seed_guard(tmp_path, monkeypatch):
    """Fit both heads with native arrays and verify checkpoint tamper detection."""
    s, c, prior, _, _ = _field(4)
    parent = baseline.package_model({}, {})
    monkeypatch.setattr(baseline, "predict", lambda *args, **kwargs: (prior, {}))
    row = {
        "seed": 331,
        "s": s,
        "c": c,
        "xhi": prior,
        "redshift": 6.5,
        "box_len": 8.0,
        "periods": 8,
    }
    with pytest.raises(ValueError, match="seed"):
        operator.fit(parent, [row], spectral_cases=[row], training_seeds=[332])
    spectral = dict(row, seed=332)
    with pytest.raises(ValueError, match="seed"):
        operator.fit(parent, [row], spectral_cases=[spectral], training_seeds=[331])
    fitted = operator.fit(
        parent, [row], spectral_cases=[spectral], training_seeds=[331, 332]
    )
    assert fitted["head"]["seeds"] == [331, 332]
    path = tmp_path / "weights.json"
    operator.save(path, fitted)
    assert operator.load(path)["sha256"] == fitted["sha256"]
    forged = json.loads(path.read_text())
    forged["head"]["coef"][0] += 1.0
    path.write_text(json.dumps(forged))
    with pytest.raises(ValueError, match="checksum"):
        operator.load(path)
