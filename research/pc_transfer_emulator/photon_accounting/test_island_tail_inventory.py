"""Exercise the periodic plane summary and deployed scalar prediction path."""

import json

import numpy as np
import pytest

from . import island_competition_inventory as competition
from . import island_conditional_inventory as prior
from . import island_learned_inventory as base
from . import island_tail_inventory as tail
from . import island_tail_search as search
from .test_island_competition_inventory import _GEO, _SEEDS, _case, _field


@pytest.fixture(scope="module")
def example():
    """Fit a model on deliberately interleaved repeated source patterns."""
    rows = [
        _case(seed, e, t)
        for e, t in ((0.84, 1e-5), (0.98, 0.002), (1.005, 0.005), (1.03, 0))
        for seed in _SEEDS
    ]
    parent = prior.fit(
        rows, training_seeds=_SEEDS, field_model=_field(5), directions=1536
    )
    field = _field(11)
    model = tail.fit(parent, iter(rows), training_seeds=_SEEDS, field_model=field)
    assert "tail" not in parent
    assert "competition" not in model
    head = next(iter(model["tail"]["heads"].values()))
    assert len(head["profiles"]) == len(_SEEDS)
    assert len(head["index"]) == len(rows)
    assert len(head["members"]) == 2
    return rows, parent, field, json.loads(json.dumps(model, allow_nan=False))


def test_cubic_periodic_summary():
    """Preserve coordinate symmetries and distinguish different plane arrangements."""
    s, c = np.random.default_rng(1).lognormal(size=(2, 8, 8, 8))

    def move(x):
        return np.roll(x.transpose(2, 0, 1)[::-1], (2, -4, 1), (0, 1, 2))

    original = tail._coverage(c, tail._planes(s))
    transformed = tail._coverage(move(c), tail._planes(move(s)))
    np.testing.assert_allclose(original, transformed, rtol=1e-13)
    # Same brightness histogram and source field, different plane coverage.
    b = np.zeros_like(c)
    b[0] = 0.5
    aligned = tail._coverage(b, tail._planes(s))
    b = np.random.default_rng(1).permutation(b.ravel()).reshape(b.shape)
    assert not np.allclose(aligned, tail._coverage(b, tail._planes(s)))


def test_profile_alignment_and_positive_tail_transform():
    """Compare shared CNN statistics and invert the inventory coordinates."""
    row = _case(47, 0.99, 0.002)
    args = row["s"], row["c"], [_field(5), _field(11)], tuple(_GEO.values())
    profile = tail._profile(*args)
    assert profile.shape == (290,)
    np.testing.assert_allclose(profile[:130], competition._profile(*args))
    energy = np.array([0.8, 0.999, 1, 1.01, 1.02])
    target = np.array([1e-8, 1e-3, 0.003, 0.001, 1e-16])
    for exponent, *_ in tail._MEMBERS:
        u, total = tail._encode(energy, target, exponent)
        x = 0.04**exponent * u
        m = ((total - x) / 2) ** (1 / exponent)
        r = ((total + x) / 2) ** (1 / exponent)
        np.testing.assert_allclose(np.minimum(r, m), target, rtol=1e-11, atol=0)
        np.testing.assert_allclose(r - m, energy - 1, rtol=0, atol=1e-15)


def test_order_ledger_and_common_rescaling(example):
    """Check a shared response domain, its dark limit and geometric fallback."""
    _, parent, _, model = example
    row = _case(47, 1.01, 0.002)
    s, c = row["s"], row["c"]
    x, y, e = base.curve(model, s, c, **_GEO)
    xx, yy, _ = tail.curve(model, s * 0.98, c, **_GEO)
    np.testing.assert_array_equal(x, xx)
    np.testing.assert_allclose(y, yy, atol=1e-12, rtol=0)
    assert np.all(np.diff(y) >= -1e-14)
    assert np.all(np.diff(x - y) >= -1e-14)
    assert np.all(y >= np.maximum(0, x - 1) - 1e-14)
    assert np.all(y <= x)
    mass, reserve = base.predict_mass(model, s, c, **_GEO)
    assert mass == pytest.approx(1 - e + reserve, rel=0, abs=1e-14)
    assert base.predict_mass(model, 0 * s, c, **_GEO) == (1.0, 0.0)
    assert base.predict_mass(model, 1.1 * s, c, **_GEO)[0] == 0
    other = {**_GEO, "redshift": 7.0}
    assert base.predict_mass(model, s, c, **other) == base.predict_mass(
        parent, s, c, **other
    )


def test_training_domain_and_schema(example):
    """Reject incompatible checkpoints and out-of-split training examples."""
    rows, parent, field, model = example
    kwargs = {"training_seeds": _SEEDS, "field_model": field}
    for update in ({"directions": 384}, {"doses": 31}):
        data = [dict(r, **update) for r in rows]
        assert tail.fit(parent, data, **kwargs) is parent
    with pytest.raises(ValueError, match="outside training_seeds"):
        tail.fit(parent, [_case(47, 0.9, 0.001)], **kwargs)
    with pytest.raises(ValueError, match="original conditional"):
        tail.fit(model, rows, **kwargs)
    invalid = {**model, "tail": {**model["tail"], "schema": "invalid"}}
    with pytest.raises(ValueError, match="Unsupported tail"):
        base.curve(invalid, rows[0]["s"], rows[0]["c"], **_GEO)


def test_search_matches_scalar_members():
    """The search and deployed fits should agree on identical inversion grids."""
    rng = np.random.default_rng(31)
    raw = rng.normal(size=(27, 290))
    e = np.linspace(0.85, 1.024, len(raw))
    t = rng.uniform(1e-6, 0.006, size=len(raw))
    m = np.maximum(1 - e, 0) + t
    r = np.maximum(e - 1, 0) + t
    targets = np.array([e, m, r, np.zeros_like(r)])
    train, test = np.arange(20), np.arange(20, 27)
    centered = raw - raw[train].mean(axis=0)
    for spec in tail._MEMBERS:
        params = tail._member(e[train], t[train], centered[train], train, spec)
        sim = search._geometry(raw, train, spec[-1], 0.0)
        p = search._predict(targets, [(train, test)], [sim], (*spec, "sum", 0), n=1201)
        for i in test:
            products = centered[train] * centered[i]
            value = tail._predict(params, e[i : i + 1], products, train)
            assert value[0] == pytest.approx(p[i], abs=1e-14, rel=0)
