"""Test native-only angular features, bounded inference and held-out seed exclusion."""

import json

import numpy as np
import pytest

from . import island_context_model as context
from . import island_emulator as baseline
from .island_pilot import _draw


def test_fluence_uses_periodic_8L_and_is_translation_equivariant(monkeypatch):
    """Follow a source and its shielding across opposite box faces."""
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    starts, offsets, weights = context._paths(16)
    assert len(weights) == 384
    assert len(starts) == 385
    assert starts[-1] == len(offsets)
    assert offsets.min() == -8
    assert offsets.max() == 7
    assert np.isclose(sum(weights), 1.0)
    source, capacity = _draw(123)
    incident, onset = context._fluence(source, capacity)
    assert incident.max() > 1
    assert np.all((onset >= 0) & (onset <= 1))
    shift, axes = (4, -3, 7), (0, 1, 2)
    shifted = context._fluence(*(np.roll(a, shift, axes) for a in (source, capacity)))
    for a, b in zip((incident, onset), shifted, strict=True):
        np.testing.assert_allclose(np.roll(a, shift, axes), b, atol=1e-12, rtol=1e-12)


def test_context_fit_predict_and_inventory(monkeypatch):
    """Reject split leakage and preserve the budget and spatial bounds on unseen input layouts."""
    monkeypatch.setenv("OMP_NUM_THREADS", "1")
    source, capacity = _draw(456)
    prior, reserve = baseline.frozen(source, capacity, box_len=32.0)
    sample = (456, source, capacity, prior, reserve, prior, prior)
    with pytest.raises(ValueError, match="training split"):
        context.fit([sample], training_seeds=[123], box_len=32.0)
    model = context.fit([sample], training_seeds=[456], box_len=32.0)
    field, audit = context.predict(
        json.loads(json.dumps(model)),
        np.asfortranarray(source),
        np.asfortranarray(capacity),
        prior,
        reserve,
        box_len=32.0,
    )
    assert np.all(
        (field >= 0.0)
        & (field <= context.local_bound(source, capacity, 6.5, 32.0) + 1e-12)
    )
    assert audit["relative_photon_residual"] < 1e-12
    assert np.isclose(
        np.sum((1.0 - field) * capacity) + audit["predicted_unabsorbed"],
        source.sum(),
        rtol=1e-12,
    )
    with pytest.raises(ValueError, match="configuration"):
        context.predict(model, source, capacity, prior, reserve, box_len=64.0)
    uniform, check = context.predict(
        model, source * 0.0, capacity, np.ones_like(prior), 0.0, box_len=32.0
    )
    assert check["relative_photon_residual"] == 0.0
    np.testing.assert_array_equal(uniform, np.ones_like(prior))
