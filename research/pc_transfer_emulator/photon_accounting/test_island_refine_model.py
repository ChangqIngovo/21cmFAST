"""Frozen replay, mixed-reserve projection and input-only correction tests."""

import json

import numpy as np
import pytest

from . import island_ordered_model as parent
from . import island_refine_model as model
from . import island_static_model as network
from .test_island_ordered_model import _inputs


def _sample(seed: int) -> tuple:
    s, c = _inputs(seed)
    f, rate = parent.prepare(s, c)
    return {384: f, "rate": rate}, np.clip(f.base + 0.003, 0, f.upper)


def test_refined_prediction() -> None:
    """Serialize one training fold and keep both inventory and shape controls distinct."""
    samples = [_sample(i) for i in (109, 110)]
    base = parent.fit(samples, steps=5)
    head = json.loads(json.dumps(model.fit(base, samples, steps=3)))
    state, _ = _sample(111)
    f = state[384]
    old = parent._decode(base, f, state["rate"], ("guarded43", "rate37"))
    expected = 0.5 * (old["guarded43"][1]["reserve"] + old["rate37"][1]["reserve"])
    pred = model.predict_all(head, state)
    assert set(pred) == set(model.MODES)
    np.testing.assert_array_equal(pred["guarded43"][0], old["guarded43"][0])
    mixed = network.project(f, old["guarded43"][0], expected)
    np.testing.assert_allclose(pred["mixed43"][0], mixed[0], rtol=0, atol=1e-12)
    for mode, (x, audit) in pred.items():
        selected = model._decode(head, state, (mode,))[mode][0]
        np.testing.assert_array_equal(x, selected)
        assert np.all(x >= 0)
        assert np.all(x <= f.upper)
        assert audit["relative_photon_residual"] < 1e-12
        if mode != "guarded43":
            assert audit["reserve"] == pytest.approx(expected, abs=1e-12, rel=0)
        if mode in ("robust38", "boundary38"):
            assert audit["spectral_guard"]["max_relative_change"] <= 0.015000001
    with pytest.raises(ValueError, match="schema"):
        model.predict_all({**head, "schema": "stale"}, state)
    with pytest.raises(ValueError, match="L256"):
        model.predict(head, np.ones((8,) * 3), np.ones((8,) * 3), mode="boundary38")


def test_local_limit() -> None:
    """Suppress excessive head disagreement, keeping bounds and moderate corrections."""
    x = np.array([0.0, 0.5, 1.0])
    q = np.array([0.2, 0.5, 0.94])
    t = np.array([0.8, 0.51, 0.1])
    result = model._limited(x, q, t)
    np.testing.assert_allclose(result, [0.2045, 0.5075, 0.9355], atol=1e-12, rtol=0)


def test_inventory_has_no_holdout_override() -> None:
    """Without active escape the two reserve predictors can coincide."""
    samples = [_sample(109)]
    base = parent.fit(samples, steps=3)
    head = model.fit({**base, "rate": None}, samples, steps=3)
    state, _ = _sample(110)
    out = model.predict_all(head, state)
    assert not out["mixed43"][1]["used_rate_fit"]
    assert out["mixed43"][1]["reserve"] == pytest.approx(
        out["guarded43"][1]["reserve"], abs=1e-12
    )


def test_reproducible_control_split() -> None:
    """Two independent panels each sample both concentrations at every energy."""
    from . import island_ordered_control as control

    test = control._refine_cases(0.95)
    assert len(test) == 24
    assert len({i for i, j, e in test}) == 12
    assert not set(range(16, 20)).intersection({i for i, j, e in test})
    for start in (0, 12):
        cases = test[start : start + 12]
        for e in (0.92, 0.95, 0.98):
            assert sum(m == e for _, _, m in cases) == 4
            assert sorted(j for _, j, m in cases if m == e) == [-1, -1, 1, 1]
