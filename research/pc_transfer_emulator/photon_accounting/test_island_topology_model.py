"""Regression checks for the seven-grid correction on ordered features."""

import json
from dataclasses import replace

import numpy as np
import pytest

from . import island_ordered_model as original
from . import island_refine_model as parent
from . import island_topology_model as model
from .test_island_ordered_model import _inputs


def _sample(index: int) -> tuple:
    s, c = _inputs(index)
    f, rate = original.prepare(s, c)
    coarse = original.ordered.prepare(s, c, directions=96)
    return {384: f, 96: coarse, "rate": rate}, np.clip(f.base + 0.003, 0, f.upper)


def test_gradient() -> None:
    """Check a shared face and a fixed neighbor against finite differences."""
    x = np.array([0.899, 0.89, 0.92])
    groups = np.array([[0, 1, 2, 3, 4, 5, 6], [1, 0, 7, 8, 9, 10, 11]])
    frozen = np.full(9, 0.23)
    label = np.array([True, False])
    loss, grad = model._joint(x, groups, frozen, label)
    assert loss > 0
    for j, eps in enumerate(1e-6 * np.eye(len(x))):
        a = model._joint(x + eps, groups, frozen, label)[0]
        b = model._joint(x - eps, groups, frozen, label)[0]
        assert grad[j] == pytest.approx((a - b) / 2e-6, abs=2e-8)
    assert grad[0] < 0
    assert grad[1] > 0
    assert grad[2] > 0


def test_late_rate() -> None:
    """An early rate of 0.8 and late rate of 0.2 with one quarter dose left."""
    x = np.zeros((3, 34))
    x[0, 32] = 0.02
    x[0, 6] = 0.02 + 0.8 / 32 + 0.2 / 128
    x[0, 31] = 0.2 / 128 / x[0, 6]
    x[0, 33] = np.log(2)
    x[1, 6] = 0.8 / 32
    x[1, 33] = np.log1p(0.8)
    share, remaining = model._late(x, np.ones(3))
    np.testing.assert_allclose(share, [0.2, 0, 0], rtol=0, atol=1e-8)
    np.testing.assert_allclose(remaining, [0.25, 0, 0], rtol=0, atol=1e-8)


def test_isolation_and_periodic_attachment() -> None:
    """Open the correction on isolated cells as well as adjacent weak faces."""
    x = np.zeros((8,) * 3)
    x[0, 0, 0] = 0.9
    x[-1, 0, 0] = 0.9
    w = model._window(x, np.array([0, 7 * 64]))
    assert w.min() > 0.95
    x[-1, 0, 0] = 0
    assert model._window(x, np.array([0]))[0] > 0.99
    x[1, 0, 0] = x[0, 1, 0] = 1
    assert model._window(x, np.array([0]))[0] < 0.02


def test_heldout_forecast_and_ablations() -> None:
    """Check serialization, frozen replay, single-view parity and physical bounds."""
    train = [_sample(i) for i in (30, 31)]
    baseline = parent.fit(original.fit(train, steps=4), train, steps=4)
    head = json.loads(json.dumps(model.fit(baseline, train)))
    state, _ = _sample(33)
    x0, a0 = parent._decode(baseline, state, ("boundary38",))["boundary38"]
    outputs = model.predict_all(head, state)
    assert set(outputs) == set(model.MODES)
    np.testing.assert_array_equal(outputs["boundary38"][0], x0)
    for mode, (x, a) in outputs.items():
        single = dict(state)
        if mode not in model.DUAL:
            del single[96]
        np.testing.assert_array_equal(model._decode(head, single, (mode,))[mode][0], x)
        assert np.all(x >= 0)
        assert np.all(x <= state[384].upper)
        assert a["reserve"] == pytest.approx(a0["reserve"], abs=1e-12, rel=0)
        assert a["relative_photon_residual"] < 1e-12
        assert a["spectral_guard"]["max_relative_change"] <= 0.015000001
    with pytest.raises(ValueError, match="schema"):
        model.predict_all({**head, "schema": "other"}, state)
    with pytest.raises(ValueError, match="96"):
        model.predict_all(head, {384: state[384], "rate": state["rate"]})
    empty = replace(state[384], ids=np.array([], dtype=int), features=np.empty((0, 34)))
    assert (
        model._fit([(dict(state) | {384: empty}, train[0][1])], dual=False, joint=True)
        is None
    )


def test_unseen_topology_cases() -> None:
    """Keep the last 48 controls apart from fitting and development fields."""
    from . import island_ordered_control as control

    keys = control._topology_cases(0.9551535)
    assert len(keys) == 48
    other = control._topology_cases(0.9551535, confirmation=True)
    assert len(other) == 24
    assert {i for i, j, e in other} == set(range(94, 106))
    assert {k[0] for k in keys} == set(range(70, 94))
    for arm in (-1, 1):
        for energy in (0.92, 0.9551535, 0.98):
            assert sum((j, e) == (arm, energy) for _, j, e in keys) == 8


def test_support_is_one_sided_and_continuous() -> None:
    """Coarse neutral evidence attenuates a decrease but cannot add neutral gas."""
    anchor = np.full(4, 0.915)
    x = np.array([0.885, 0.885, 0.885, 0.935])
    coarse = np.array([0.75, 0.9, 0.99, 0.99])
    out = model._support(anchor, x, coarse)
    np.testing.assert_allclose(out[:2], [0.885, 0.9], rtol=0, atol=1e-7)
    assert out[2] > 0.914
    assert out[2] < anchor[2]
    assert out[3] == x[3]
