"""Test scalar competition fits with actual periodic feature projections."""

import json

import numpy as np
import pytest

from . import island_competition_inventory as competition
from . import island_conditional_inventory as prior
from . import island_distilled_field as cnn
from . import island_learned_inventory as base

_GEO = {"redshift": 6.5, "box_len": 8.0, "periods": 8}
_SEEDS = tuple(range(5))


def _case(seed, e, tail):
    s, c = np.random.default_rng(seed).lognormal(size=(2, 4, 4, 4))
    return {
        **_GEO,
        "seed": seed,
        "s": s * (e * c.sum() / s.sum()),
        "c": c,
        "directions": 1536,
        "doses": 32,
        "xhi": np.full_like(c, max(0, 1 - e) + tail),
        "unabsorbed_per_H": max(0, e - 1) + tail,
    }


def _field(seed):
    row = _case(17, 0.94, 0.001)
    x, _ = cnn._native(row["s"], row["c"], 6.5, 8, 8)
    weights = cnn._weights(np.random.default_rng(seed), x.shape[-1])
    return {
        "schema": cnn.SCHEMA,
        "training_seeds": list(_SEEDS),
        "weights": [w.tolist() for w in weights],
    }


@pytest.fixture(scope="module")
def training():
    """Create matched, independently seeded CNN checkpoints and a prior."""
    data = [
        _case(seed, e, t)
        for seed in _SEEDS
        for e, t in [(0.84, 1e-5), (0.97, 0.002), (1.005, 0.004), (1.03, 0)]
    ]
    start = prior.fit(
        data, training_seeds=_SEEDS, field_model=_field(13), directions=1536
    )
    assert "conditional" in start
    return data, start, _field(17)


def test_distinct_populations_and_ledger_inversion():
    """Recover each tail with either physical width including the knee itself."""
    e = np.array([0.8, 0.995, 1, 1.005, 1.024])
    t = np.array([2e-13, 0.002, 0.006, 0.003, 1e-16])
    labels = competition._labels(e, t)
    assert np.isfinite(labels).all()
    assert np.min(labels) > 0
    d = abs(e - 1)
    np.testing.assert_allclose(
        competition._compact_tail(d, labels[:, 0] ** 2), t, rtol=1e-8, atol=0
    )
    np.testing.assert_allclose(competition._tails(e, labels), t, rtol=1e-8, atol=0)
    labels[:, 0] = 1e-5
    assert np.all(competition._tails(e, labels) > 0)


def test_exposure_translation_rotation_and_dark_limit():
    """A periodic change of coordinates leaves the five scalar moments unchanged."""
    rng = np.random.default_rng(12)
    source, density = rng.lognormal(size=(2, 6, 6, 6))
    logits = rng.normal(size=source.shape)
    args = logits, np.ones_like(logits), source, density
    reference = competition._competition(*args)
    shifted = [np.roll(a.T[::-1], 2, axis=1) for a in args]
    np.testing.assert_allclose(competition._competition(*shifted), reference)
    dark = competition._competition(logits, np.zeros_like(logits), source, density)
    np.testing.assert_array_equal(dark, np.zeros(5))


def test_training_guards_and_no_unsupported_profiles(training, monkeypatch):
    """Require compatible full-dose, split-safe labels before running either CNN."""
    data, start, field = training

    def fail(*args):
        pytest.fail("Unsupported calibration should not run the CNNs")

    monkeypatch.setattr(competition, "_profile", fail)

    def fit(rows):
        return competition.fit(start, rows, training_seeds=_SEEDS, field_model=field)

    assert fit([{**r, "doses": 31} for r in data]) is start
    assert fit([{**r, "directions": 384} for r in data]) is start
    assert fit([{**r, "box_len": 16.0} for r in data]) is start
    assert fit([r for r in data if r["seed"] != 1]) is start
    assert fit([r for r in data if r["unabsorbed_per_H"] <= 0.002]) is start
    with pytest.raises(ValueError, match="outside training_seeds"):
        fit([_case(18, 0.9, 0.001)])
    with pytest.raises(ValueError, match="ledger"):
        fit([{**data[0], "unabsorbed_per_H": 0.1}])
    with pytest.raises(ValueError, match="prior completion"):
        fit([_case(0, 1.031, 1e-5)])
    with pytest.raises(ValueError, match="CNN"):
        competition.fit(
            start,
            data,
            training_seeds=_SEEDS,
            field_model={**field, "training_seeds": [26]},
        )


def test_checkpoint_and_ordering(training, monkeypatch):
    """Retain both monotone ledgers and reuse one probe vector per training cube."""
    data, start, field = training
    profile = competition._profile
    calls = []

    def tracked(*args):
        calls.append(True)
        return profile(*args)

    monkeypatch.setattr(competition, "_profile", tracked)
    upgraded = competition.fit(
        start, iter(data), training_seeds=_SEEDS, field_model=field
    )
    assert len(calls) == len(_SEEDS)
    assert "competition" not in start
    model = json.loads(json.dumps(upgraded, allow_nan=False))
    row = _case(31, 1.005, 0.001)
    s, c = row["s"], row["c"]
    x, q, e = competition.curve(model, s, c, **_GEO)
    assert np.all(np.diff(x) > 0)
    assert min(np.diff(q)) >= -1e-14
    assert min(np.diff(x - q)) >= -1e-14
    assert np.all(q >= np.maximum(x - 1, 0) - 1e-14)
    assert np.all(q <= x)
    xx, qq, _ = competition.curve(model, 0.93 * s, c, **_GEO)
    np.testing.assert_array_equal(x, xx)
    np.testing.assert_allclose(q, qq, rtol=0, atol=1e-12)
    m, reserve = base._mass_at(model, s, c, x, q, e, **_GEO)
    assert m == pytest.approx(1 - e + reserve, rel=0, abs=1e-14)
    assert base._mass_at(model, 1.1 * s, c, x, q, 1.1 * e, **_GEO)[0] == 0
    other = {**_GEO, "redshift": 6.4}
    gx, gy, _ = competition.curve(model, s, c, **other)
    px, py, _ = base.curve(start, s, c, **other)
    np.testing.assert_array_equal(gx, px)
    np.testing.assert_array_equal(gy, py)
    competition.curve(model, s * 0, c, **_GEO)
    assert len(calls) == len(_SEEDS) + 2
    model["competition"]["schema"] = "unsupported"
    with pytest.raises(ValueError, match="Unsupported"):
        competition.curve(model, s, c, **_GEO)
