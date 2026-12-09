"""Verify validation locking and blind split boundaries for the follow-up pilot."""

from types import SimpleNamespace

import numpy as np
import pytest

from . import island_revision_pilot as study


def test_blind_only_after_weights_and_code_lock(tmp_path, monkeypatch):
    """Read only development IDs when locking, then reject a modified model before blind I/O."""
    x = np.full((2,) * 3, 0.3)
    ids = []

    def sample(work, seed, threads):
        ids.append(seed)
        return seed, x, x, x, 1, x, x

    def evaluate(models, samples):
        fields = list(samples)
        assert fields
        return {name: {} for name in models}, {}, []

    def fit(samples, **kwargs):
        return {"test_seeds": [s[0] for s in samples]}

    monkeypatch.setattr(study.data, "sample", sample)
    monkeypatch.setattr(study, "_evaluate", evaluate)
    monkeypatch.setattr(study, "_module", lambda name: SimpleNamespace(fit=fit))
    monkeypatch.setattr(study.previous, "fit", fit)
    monkeypatch.setattr(study.decision, "choose", lambda scores, old: "patch_model")
    monkeypatch.setattr(study.decision, "compare", lambda *args: {})
    study.lock(tmp_path, tmp_path, 1)
    assert ids == [*study.data.TRAIN, *study.data.VALIDATION]
    assert (tmp_path / "forecast.json").is_file()
    ids.clear()
    study.blind(tmp_path, tmp_path, 1)
    assert ids == list(study.data.BLIND)
    ids.clear()
    monkeypatch.setattr(study, "_sources", dict)
    with pytest.raises(ValueError, match="validation lock"):
        study.blind(tmp_path, tmp_path, 1)
    assert not ids
