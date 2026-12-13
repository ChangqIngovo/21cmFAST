"""Check fixed-weight stress panels and native reference independence."""

import json
from pathlib import Path

import numpy as np
import pytest

from . import island_event_verify as verify


def test_stress_design() -> None:
    """Both arms use the same yield outside the original test range."""
    keys = verify.stress_keys()
    assert len(keys) == 24
    assert len({ic for ic, _, _ in keys}) == 12
    assert sorted({e for _, _, e in keys}) == [0.8, 0.88, 0.99, 0.998]
    assert [(i, 1, e) for i, _, e in keys[::2]] == keys[1::2]


def test_native_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Score both angular references after freezing the predictions."""
    s, c = verify.control.synthetic._source(121, -1, 0.9551535)
    trial = np.clip(1 - s / c, 0, 1)
    path = tmp_path / "head.json"
    path.write_text(json.dumps({"schema": verify.model.SCHEMA}))
    calls = []

    def predict(head: dict, state: tuple) -> dict:
        assert not calls
        np.testing.assert_array_equal(state[0], s)
        np.testing.assert_array_equal(state[1], c)
        return {"test": (trial, {"reserve": 0.0, "onset_stopped": True})}

    def reference(a, b, *, directions, **kwargs):
        calls.append(directions)
        assert kwargs["box_len"] == 64.0
        assert kwargs["periods"] == 8
        return {"xhi_stages": [None, trial]}

    monkeypatch.setattr(verify.model, "prepare", lambda a, b: (a, b))
    monkeypatch.setattr(verify.model, "predict_all", predict)
    monkeypatch.setattr(verify.trajectory, "native_trajectory", reference)
    work = tmp_path / "work"
    verify.native(path, work, ic=121, arm=-1, energy=0.9551535, threads=1)
    assert calls == [96, 384]
    result = json.loads((work / "field.json").read_text())
    assert result["scores"]["test"]["mae"] == 0
    assert not result["full_release_passed"]
    with pytest.raises(ValueError, match="output"):
        verify.native(path, work, ic=121, arm=-1, energy=0.9551535, threads=1)
    with pytest.raises(ValueError, match="IC"):
        verify.native(path, work, ic=16, arm=1, energy=0.9551535, threads=1)
