"""Exercise the two-probe inventory with real periodic CNN projections."""

import json

import numpy as np
import pytest

from . import island_conditional_inventory as prior
from . import island_distilled_field as cnn
from . import island_learned_inventory as base
from . import island_survival_inventory as survival

_GEO = {"redshift": 6.5, "box_len": 8.0, "periods": 8}
_SEEDS = tuple(range(5))


def _row(seed, energy, tail):
    rng = np.random.default_rng(seed)
    c, s = rng.lognormal(size=(2, 4, 4, 4))
    return {
        **_GEO,
        "seed": seed,
        "s": s * (energy * c.sum() / s.sum()),
        "c": c,
        "xhi": np.full_like(c, max(1 - energy, 0) + tail),
        "unabsorbed_per_H": max(energy - 1, 0) + tail,
        "directions": 1536,
        "doses": 32,
    }


def _cnn(seed):
    r = _row(0, 0.9, 0.001)
    x, _ = cnn._native(r["s"], r["c"], 6.5, 8.0, 8)
    w = cnn._weights(np.random.default_rng(seed), x.shape[-1])
    return {
        "schema": cnn.SCHEMA,
        "training_seeds": list(_SEEDS),
        "weights": [p.tolist() for p in w],
    }


@pytest.fixture(scope="module")
def trial():
    """Use one independently initialized field for each side of the split."""
    data = [
        _row(i, e, t)
        for i in _SEEDS
        for e, t in (
            (0.84, 0.0001),
            (0.95, 0.0004),
            (1.005, 0.002),
            (1.017, 0.0001),
            (1.03, 0.0),
        )
    ]
    frozen = prior.fit(
        data, training_seeds=_SEEDS, field_model=_cnn(73), directions=1536
    )
    assert "conditional" in frozen
    extra = _cnn(79)
    updated = survival.fit(frozen, iter(data), training_seeds=_SEEDS, field_model=extra)
    assert "survival" not in frozen
    assert "survival" in updated
    return data, frozen, extra, json.loads(json.dumps(updated, allow_nan=False))


def test_ordered_reserve_and_exact_completion(trial):
    """Preserve independently measured completion and both monotone ledgers."""
    model = trial[-1]
    row = _row(92, 1.005, 0.0005)
    s, c = row["s"], row["c"]
    xs, ys, _ = base.curve(model, s, c, **_GEO)
    assert np.all(np.diff(xs) > 0)
    assert np.min(np.diff(ys)) >= -1e-14
    assert np.min(np.diff(xs - ys)) >= -1e-14
    assert np.all(ys >= np.maximum(0, xs - 1) - 1e-14)
    assert np.all(ys <= xs)
    zz, ss, _ = base.curve(model, s * 1.012, c, **_GEO)
    np.testing.assert_array_equal(zz, xs)
    np.testing.assert_allclose(ss, ys, atol=1e-12, rtol=0)
    mass, reserve = base.predict_mass(model, s, c, **_GEO)
    assert 0 < mass < 1
    assert mass == pytest.approx(1 - 1.005 + reserve, abs=2e-14, rel=0)
    assert base.predict_mass(model, s * 1.1, c, **_GEO)[0] == 0
    assert base.predict_mass(model, s * 0, c, **_GEO) == (1, 0)


def test_split_direction_and_coverage_guards(trial, monkeypatch):
    """Keep the entire older estimator if a compatible cohort is unavailable."""
    data, baseline, field, _ = trial

    def reject(*_args, **_kw):
        pytest.fail("A disabled survival head should not use a CNN")

    monkeypatch.setattr(survival, "_profile", reject)

    def fit(rows):
        return survival.fit(baseline, rows, training_seeds=_SEEDS, field_model=field)

    assert fit([{**r, "directions": 384} for r in data]) is baseline
    assert fit([r for r in data if r["seed"] != 1]) is baseline
    assert fit([r for r in data if r["unabsorbed_per_H"] < 0.001]) is baseline
    assert fit([{**r, "redshift": 7} for r in data]) is baseline
    with pytest.raises(ValueError, match="outside training_seeds"):
        fit([_row(10, 0.93, 0.002)])
    with pytest.raises(ValueError, match="training_seeds"):
        survival.fit(
            baseline,
            data,
            training_seeds=_SEEDS,
            field_model={**field, "training_seeds": [10]},
        )
    with pytest.raises(ValueError, match="ledger"):
        fit([{**data[0], "unabsorbed_per_H": 0.1}])


def test_probe_reuse_and_unseen_geometry(trial, monkeypatch):
    """Share both exposures across all source scales and bypass unsupported boxes."""
    data, baseline, field, model = trial
    observed = []
    impl = survival._profile

    def measure(*args, **kwargs):
        observed.append(1)
        return impl(*args, **kwargs)

    monkeypatch.setattr(survival, "_profile", measure)
    survival.fit(baseline, data, training_seeds=_SEEDS, field_model=field)
    assert len(observed) == len(_SEEDS)
    s, c = data[0]["s"], data[0]["c"]
    base.curve(model, s, c, **_GEO)
    assert len(observed) == len(_SEEDS) + 1
    other = {**_GEO, "box_len": 16.0}
    assert base.predict_mass(model, s, c, **other) == base.predict_mass(
        baseline, s, c, **other
    )
    assert len(observed) == len(_SEEDS) + 1


def test_full_dose_and_detectable_residual(trial):
    """Do not infer physical completion from subtraction of two rounded ledgers."""
    data, baseline, field, _ = trial
    prefixes = [{**r, "doses": 31} for r in data]
    assert (
        survival.fit(baseline, prefixes, training_seeds=_SEEDS, field_model=field)
        is baseline
    )
    row = _row(1, 1.017, 0.0)
    row["xhi"].flat[0] = 1e-14
    row["unabsorbed_per_H"] = np.nextafter(1.017 - 1.0, 0.0)
    tail, complete = survival._observation(row, 1.017, row["c"])
    assert not complete
    assert tail == np.average(row["xhi"], weights=row["c"])
    assert tail > 0
    with pytest.raises(ValueError, match="prior completion"):
        survival.fit(
            baseline, [_row(1, 1.031, 0.0002)], training_seeds=_SEEDS, field_model=field
        )


def test_bias_features_have_finite_uniform_limits():
    """Dark regions and a homogeneous hydrogen field do not require slope labels."""
    c = np.ones((4, 4, 4))
    s = np.zeros_like(c)
    s[0] = 3
    bias = survival._source_bias(s, c)
    assert np.isfinite(bias).all()
    np.testing.assert_allclose(bias, survival._source_bias(3 * s, 0.7 * c), atol=1e-12)


def test_algebraic_width_inversion():
    """Recover both ledger terms on either side and at equal inventories."""
    z = 0.003
    head = {
        "centres": [[0.0]],
        "mean": [0.0],
        "scale": [1.0],
        "weights": [0.0],
        "intercept": z,
        "energies": [1.0],
        "bounds": [1e-10, 1.0],
    }
    e = np.array([0.9, 0.999, 1.0, 1.001, 1.02])
    reserve = survival._predict(head, e, [0.0], algebraic=True)
    mass = reserve - (e - 1)
    np.testing.assert_allclose(2 * np.sqrt(reserve * mass), z, rtol=1e-13)
    assert reserve[2] == z / 2
    # Check that a tiny reserve survives cancellation at E < 1.
    head["intercept"] = 1e-10
    tiny = survival._predict(head, e, [0.0], algebraic=True)
    assert tiny[0] == pytest.approx(2.5e-20, rel=1e-12, abs=0)


def test_product_checkpoint_compatibility(trial):
    """Keep softplus checkpoints unchanged and preserve physical ordering."""
    data, baseline, field, history = trial
    kwargs = {"training_seeds": _SEEDS, "field_model": field}
    fitted = survival.fit(baseline, data, algebraic=True, **kwargs)
    model = json.loads(json.dumps(fitted, allow_nan=False))
    assert model["survival"]["schema"] == survival.ALGEBRAIC_SCHEMA
    assert history["survival"]["schema"] == survival.SCHEMA
    assert survival.fit(baseline, data, algebraic=False, **kwargs) == history
    s, c = data[0]["s"], data[0]["c"]
    grid, reserve, _ = base.curve(model, s, c, **_GEO)
    assert np.min(np.diff(reserve)) >= -1e-14
    assert np.min(np.diff(grid - reserve)) >= -1e-14
    assert np.all(reserve >= np.maximum(grid - 1, 0) - 1e-14)
    assert np.all(reserve <= grid)
    assert not np.array_equal(reserve, base.curve(history, s, c, **_GEO)[1])
    for e in (0.94, 1.0, 1.005, 1.018, 1.05):
        mass, r = base.predict_mass(model, s * (e * c.sum() / s.sum()), c, **_GEO)
        assert mass == pytest.approx(1 - e + r, rel=0, abs=1e-14)
        if e == 1.05:
            assert mass == 0
    model["survival"]["schema"] = "invalid"
    with pytest.raises(ValueError, match="Unsupported survival"):
        base.curve(model, s, c, **_GEO)


def test_rounded_lower_endpoint_is_included(trial):
    """Retain the nominal 0.8 endpoint after rescaling and serializing a cube."""
    data, baseline, field, _ = trial
    edge = _row(0, 0.8, 0.0001)
    edge["s"] = 0.8 * edge["c"]
    edge["s"] *= 1 - 2 * np.finfo(float).eps
    assert (
        float(edge["s"].sum(dtype=np.longdouble) / edge["c"].sum(dtype=np.longdouble))
        < 0.8
    )
    outside = _row(0, 0.8 - 1e-9, 0.0001)
    fitted = survival.fit(
        baseline, [*data, edge, outside], training_seeds=_SEEDS, field_model=field
    )
    head = next(iter(fitted["survival"]["heads"].values()))
    assert len(head["energies"]) == len(data) + 1
    assert abs(head["support"][0] - 0.8) <= 8 * np.spacing(0.8)
