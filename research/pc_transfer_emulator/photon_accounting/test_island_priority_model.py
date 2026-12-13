"""Integration checks for the source-only arrival readouts."""

import json

import numpy as np
import pytest

from . import island_ordered_model as original
from . import island_priority_model as model
from . import island_refine_model as parent
from .test_island_ordered_model import _inputs


def _pair(seed: int) -> tuple:
    s, c = _inputs(seed)
    state = model.prepare(s + 0.055 * c, c)
    field = state[384]
    return state, np.clip(state["weak"] + 0.002, 0, field.upper)


def test_same_budget_and_single_mode_replay() -> None:
    """Freeze the baseline and require valid projected maps before scoring."""
    samples = [_pair(i) for i in (21, 22)]
    ref = parent.fit(original.fit(samples, steps=4), samples, steps=4)
    head = json.loads(json.dumps(model.fit(ref, samples, steps=4), allow_nan=False))
    s, c = _inputs(390)
    s += 0.055 * c
    state = model.prepare(s, c)
    outputs = model.predict_all(head, state)
    assert tuple(outputs) == model.MODES
    control, record = parent._decode(ref, state, ("boundary38",))["boundary38"]
    np.testing.assert_array_equal(outputs["boundary38"][0], control)
    for mode, (x, a) in outputs.items():
        assert np.all((x >= 0) & (x <= state[384].upper))
        assert a["relative_photon_residual"] < 1e-12
        if mode in model.EXIT:
            assert a["proposal_reserve"] == state["exit_per_H"]
            assert a["reserve"] == pytest.approx(outputs["exitNet"][1]["reserve"])
        elif mode in (*model.ADAPTIVE, *model.FINITE):
            assert 0 <= a["proxy_weight"] <= 1
            assert a["reserve"] == pytest.approx(
                outputs["adaptive20"][1]["reserve"], abs=1e-13, rel=0
            )
        else:
            assert a["reserve"] == pytest.approx(record["reserve"], abs=1e-13, rel=0)
        single = model.prepare(s, c, modes=(mode,))
        if mode != "supportDual":
            assert 96 not in single
        if mode in model.CHORD:
            assert "chord" in single
            assert "finite" not in single
        else:
            assert "chord" not in single
        if mode not in model.FINITE:
            assert "finite" not in single
        if mode in ("priority20", "priority20Net", "adaptive20", *model.FINITE):
            assert "weak" not in single
        np.testing.assert_allclose(
            x, model._decode(head, single, (mode,))[mode][0], rtol=0, atol=1e-12
        )
    with pytest.raises(ValueError, match="schema"):
        model.predict_all({}, state)
    with pytest.raises(ValueError, match="weak"):
        model.predict_all(head, {**state, "weak": np.full_like(c, np.nan)})
    with pytest.raises(ValueError, match="exit flux"):
        model.predict_all(head, {**state, "exit_per_H": np.nan})
    with pytest.raises(ValueError, match="L256"):
        model.predict(head, s, c, mode="priority20")


def test_consensus_and_zero_rate() -> None:
    """A high periodic neighbour protects a bridge, and zero rates remain finite."""
    state, y = _pair(22)
    f = state[384]
    x = np.zeros_like(y)
    x.ravel()[f.ids[0]] = 0.9
    i, j, k = np.unravel_index(f.ids[0], x.shape)
    adjusted = model._consensus(f, x, np.zeros_like(x))
    assert adjusted[i, j, k] == pytest.approx(0.88, abs=1e-8)
    x[(i - 1) % len(x), j, k] = 1
    assert model._consensus(f, x, np.zeros_like(x))[i, j, k] > 0.89999
    assert np.array_equal(model._consensus(f, x, np.ones_like(x)), x)
    samples = [(state, y), _pair(29)]
    ref = parent.fit(original.fit(samples, steps=3), samples, steps=3)
    head = {"controls": {"previous": ref}, "rate_scale": 0.0}
    reserve, info = model._inventory(head, {**state, "rate": 0.0})
    assert info["proxy_weight"] == 0.0
    assert np.isfinite(reserve)
