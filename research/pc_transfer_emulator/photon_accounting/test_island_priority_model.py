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
        assert a["reserve"] == pytest.approx(record["reserve"], abs=1e-13, rel=0)
        single = model.prepare(s, c, modes=(mode,))
        if mode != "supportDual":
            assert 96 not in single
        if mode in ("priority20", "priority20Net"):
            assert "weak" not in single
        np.testing.assert_allclose(
            x, model._decode(head, single, (mode,))[mode][0], rtol=0, atol=1e-12
        )
    with pytest.raises(ValueError, match="schema"):
        model.predict_all({}, state)
    with pytest.raises(ValueError, match="weak"):
        model.predict_all(head, {**state, "weak": np.full_like(c, np.nan)})
    with pytest.raises(ValueError, match="L256"):
        model.predict(head, s, c, mode="priority20")
