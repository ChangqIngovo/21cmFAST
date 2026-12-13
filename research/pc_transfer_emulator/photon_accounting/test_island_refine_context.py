"""Periodic neighborhood features and bounded, label-free inference."""

import json
from dataclasses import replace

import numpy as np
import pytest
from scipy.special import expit

from . import island_refine_context as context
from .island_static_model import Field


def _field() -> Field:
    x = np.zeros((8,) * 3)
    ids = np.array([0, 1, 2, 7, 128])
    x.ravel()[ids] = [0.90, 0.51, 0.80, 0.94, 0.86]
    features = np.zeros((len(ids), 34), dtype="f")
    features[:, 6] = [5, 1, 2, 3, 4]
    u = np.ones_like(x)
    u.flat[2] = 0.84
    return Field(features, ids, x, u, np.ones_like(x), 0.98, 0.0, np.zeros(1))


def test_region() -> None:
    """Use both periodic faces, including active neighbors outside the fit region."""
    group = context._region(_field())
    np.testing.assert_array_equal(group.ids, [0, 7, 128])
    assert group.features.shape == (3, 38)
    face_base = np.array([0.0, 0.0, 0.0, 0.0, 0.94, 0.51])
    face_incoming = np.array([0.0, 0.0, 0.0, 0.0, 3.0, 1.0])
    np.testing.assert_allclose(
        group.features[0, 13:20],
        [
            face_base.mean(),
            face_base.std(),
            0.94,
            0.51,
            face_incoming.mean(),
            face_incoming.std(),
            3.0,
        ],
        atol=1e-13,
        rtol=0,
    )
    assert group.features[0, 3] == 5


def test_face_gate(monkeypatch: pytest.MonkeyPatch) -> None:
    """Closed-form weight uses the anchor faces and leaves ineligible cells alone."""
    field = _field()
    anchor = field.base.copy()
    anchor.flat[7] = 0.92
    before = anchor.copy()
    head = context.fit([(field, field.base)], steps=2)
    monkeypatch.setattr(
        context.network, "residual", lambda head, f: np.zeros_like(f.base)
    )
    out = context.correct(head, field, anchor)
    assert out.flat[0] == pytest.approx(
        0.90 - 0.04 * expit(0.02 / 0.015), abs=1e-13, rel=0
    )
    np.testing.assert_array_equal(before, anchor)
    np.testing.assert_array_equal(out.ravel()[[1, 2]], anchor.ravel()[[1, 2]])
    assert abs(out.flat[128] - anchor.flat[128]) < 1e-12


def test_empty_and_replay() -> None:
    """Empty training or inference regions are no-ops, and model JSON round-trips."""
    f = _field()
    empty = replace(f, ids=f.ids[:0], features=f.features[:0])
    skip = json.loads(json.dumps(context.fit([(empty, empty.base)])))
    assert isinstance(skip, dict)
    np.testing.assert_array_equal(context.correct(skip, f, f.base), f.base)
    assert context.fit([]) == skip
    model = context.fit([(empty, empty.base), (f, f.base * 0.97)], steps=3)
    np.testing.assert_array_equal(context.correct(model, empty, empty.base), empty.base)
    a = context.correct(model, f, f.base)
    b = context.correct(json.loads(json.dumps(model, allow_nan=False)), f, f.base)
    np.testing.assert_array_equal(a, b)
    assert (a >= 0).all()
    assert (a <= f.upper).all()
    assert np.max(abs(a - f.base)) <= 0.04 + 1e-14
    with pytest.raises(ValueError, match="extended"):
        context.fit([(replace(f, features=f.features[:, :28]), f.base)])
    with pytest.raises(ValueError, match="anchor"):
        context.correct(model, f, f.base[0])
    with pytest.raises(ValueError, match="schema"):
        context.correct({}, f, f.base)
