"""Check the frozen-field correction to the scalar photon inventory."""

import json

import numpy as np
import pytest

from . import island_conditional_inventory as conditional
from . import island_distilled_field as spatial
from . import island_learned_inventory as base

GEO = {"redshift": 6.5, "box_len": 8.0, "periods": 8}
SEEDS = list(range(5))


def _row(seed, e, tail=0.0002):
    rng = np.random.default_rng(seed)
    c, s = rng.lognormal(size=(2, 4, 4, 4))
    s *= e * c.sum() / s.sum()
    return {
        **GEO,
        "seed": seed,
        "s": s,
        "c": c,
        "unabsorbed_per_H": max(0, e - 1) + tail,
        "xhi": np.full_like(c, max(0, 1 - e) + tail),
    }


def _field():
    x = _row(0, 1)
    channels = spatial._native(x["s"], x["c"], 6.5, 8.0, 8)[0].shape[-1]
    weights = spatial._weights(np.random.default_rng(17), channels)
    return {
        "schema": spatial.SCHEMA,
        "training_seeds": SEEDS,
        "weights": [v.tolist() for v in weights],
    }


@pytest.fixture(scope="module")
def fitted():
    """Fit a supported coeval with a resolved tail and a complete endpoint."""
    data = [
        _row(i, e, t)
        for i in SEEDS
        for e, t in ((0.92, 0.0002), (1.01, 0.002), (1.03, 0))
    ]
    model = conditional.fit(iter(data), training_seeds=SEEDS, field_model=_field())
    assert "conditional" in model
    return json.loads(json.dumps(model, allow_nan=False))


def test_curve_is_physical_and_scale_independent(fitted):
    """Preserve absorbed and escaped photon ordering and a measured zero endpoint."""
    record = _row(17, 0.99)
    s, c = record["s"], record["c"]
    x, y, e = conditional.curve(fitted, s, c, **GEO)
    assert e == pytest.approx(0.99)
    assert np.all(np.diff(x) > 0)
    assert np.all(np.diff(y) >= -1e-14)
    assert np.all(np.diff(x - y) >= -1e-14)
    assert np.all((y >= np.maximum(x - 1, 0) - 1e-14) & (y <= x))
    assert np.interp(1.01, x, y) > 0.01
    complete = x > 1.0300001
    np.testing.assert_array_equal(y[complete], x[complete] - 1)
    xx, yy, _ = conditional.curve(fitted, 1.08 * s, c, **GEO)
    np.testing.assert_array_equal(x, xx)
    np.testing.assert_allclose(y, yy, atol=1e-12, rtol=1e-10)
    pooled = {k: v for k, v in fitted.items() if k != "conditional"}
    a, b, _ = base.curve(pooled, s, c, **GEO)
    np.testing.assert_array_equal(y[x < 0.94], b[a < 0.94])


def test_unsupported_geometry_or_zero_skips_spatial_probe(fitted, monkeypatch):
    """Avoid extra field work on an unobserved box, epoch, path, or dark source."""
    monkeypatch.setattr(
        spatial, "predict", lambda *_a, **_k: pytest.fail("Unexpected CNN call")
    )
    row = _row(7, 1.006)
    pooled = {k: v for k, v in fitted.items() if k != "conditional"}
    for change in ({"redshift": 6.4}, {"box_len": 32.0}, {"periods": 6}, {}):
        geo = GEO | change
        s = row["s"] if change else 0 * row["s"]
        got = conditional.curve(fitted, s, row["c"], **geo)
        expected = base.curve(pooled, s, row["c"], **geo)
        for x, y in zip(got, expected, strict=True):
            np.testing.assert_array_equal(x, y)


def test_repeated_seeds_or_zero_tails_supply_no_active_support(monkeypatch):
    """Repeated positive examples and completed examples cannot fill a missing seed."""
    field = _field()
    monkeypatch.setattr(
        spatial, "predict", lambda *_a, **_k: pytest.fail("Unexpected CNN call")
    )
    data = (
        [_row(i, 0.93) for i in SEEDS]
        + [_row(i, 1.012) for i in [0, 1, 2, 3, 3]]
        + [_row(4, 1.03, 0)]
    )
    old = base.fit(data, training_seeds=SEEDS)
    assert conditional.fit(iter(data), training_seeds=SEEDS, field_model=field) == old
    assert conditional.fit(data, training_seeds=SEEDS) == old


def test_split_and_label_integrity():
    """Reject a field trained outside the split or contradictory neutral labels."""
    with pytest.raises(ValueError, match="outside training_seeds"):
        conditional.fit([], training_seeds=[0], field_model=_field())
    with pytest.raises(ValueError, match="outside training_seeds"):
        conditional.fit([_row(17, 1.01)], training_seeds=SEEDS, field_model=_field())
    wrong = _row(1, 1.006)
    wrong["xhi"] *= 2
    with pytest.raises(ValueError, match="disagrees"):
        conditional.fit([wrong], training_seeds=SEEDS, field_model=_field())


def test_mass_dispatch_and_single_probe_per_curve(fitted, monkeypatch):
    """Use the same conditional reserve during standalone and packaged inference."""
    row = _row(33, 1.006)
    s, c = row["s"], row["c"]
    probe = spatial.predict
    calls = []

    def observed(*args, **kwargs):
        calls.append(args[1].sum() / c.sum())
        return probe(*args, **kwargs)

    monkeypatch.setattr(spatial, "predict", observed)
    mass, reserve = base.predict_mass(fitted, s, c, **GEO)
    assert calls == pytest.approx([conditional._PROBE])
    x, y, e = conditional.curve(fitted, s, c, **GEO)
    assert reserve == pytest.approx(np.interp(e, x, y), abs=1e-14)
    assert mass == pytest.approx(reserve + 1 - e, abs=1e-14)
    assert base.predict_mass(fitted, s * 1.04, c, **GEO)[0] == 0


def test_training_probes_each_shape_once(monkeypatch):
    """Reuse the same frozen probe across different yields and prefix labels."""
    seen = []

    def observed(_model, source, capacity, **_kwargs):
        seen.append(source.sum() / capacity.sum())
        return np.zeros_like(source)

    monkeypatch.setattr(spatial, "predict", observed)
    rows = [_row(i, e) for i in SEEDS for e in (0.84, 0.93, 1.01, 1.02)]
    model = conditional.fit(rows, training_seeds=SEEDS, field_model=_field())
    assert seen == pytest.approx([conditional._PROBE] * len(SEEDS))
    assert "conditional" in model
    json.dumps(model, allow_nan=False)
