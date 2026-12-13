"""Regression tests for activation readouts and independent scoring."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from . import island_event_control as control
from . import island_event_model as model
from .test_island_ordered_model import _inputs


def test_views_and_roundtrip(monkeypatch: pytest.MonkeyPatch) -> None:
    """Both cuts have independent weights. A single prediction skips unused views."""
    a, b = _inputs(388)
    c, d = _inputs(389)
    training = model.prepare(a, b)
    head = json.loads(
        json.dumps(model.fit([(training, training["eventAll"])], steps=3))
    )
    assert set(head) >= {"chord", "event03", "eventAll"}
    state = model.prepare(c, d)
    forecasts = model.predict_all(head, state)
    assert set(forecasts) == set(model.MODES)
    for name, (x, audit) in forecasts.items():
        np.testing.assert_array_less(-1e-12, x)
        np.testing.assert_array_less(x, state[384].upper + 1e-12)
        assert audit["relative_photon_residual"] < 1e-10
        if name.startswith("event"):
            assert audit["activation"]["max_unspent"] < 1e-10
            assert audit["inventory_source"] == (
                "priority20"
                if name.endswith("Old")
                else "eventAll"
                if name.startswith("eventAll")
                else "event03"
            )
    calls = []
    encode = model.event.encode

    def record(*args, **kwargs):
        calls.append(kwargs["min_fraction"])
        return encode(*args, **kwargs)

    monkeypatch.setattr(model.event, "encode", record)
    for name in ("chordNet", "eventAllBlend", "event03Net", "eventAll"):
        x, audit = model.predict(head, c, d, mode=name)
        np.testing.assert_array_equal(x, forecasts[name][0])
        assert audit == forecasts[name][1]
    assert calls == [0.0, 0.03, 0.0]
    with pytest.raises(ValueError, match="model"):
        model.predict({}, c, d, mode="eventAll")
    with pytest.raises(ValueError, match="mode"):
        model.predict(head, c, d, mode="bad")
    bad = {**state, "eventAll_ledger": {"exit_per_H": np.nan}}
    with pytest.raises(ValueError, match="exit"):
        model.predict_all(head, bad)


def test_control(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep test labels outside training. A second run must not overwrite results."""
    seen = []

    def build(key, *, dimension):
        i, arm, energy = key
        cap = np.ones((dimension,) * 3)
        truth = np.random.default_rng(i + arm).uniform(0, 1, cap.shape)
        return {"ic": i, "x": truth}, (cap * energy, cap, truth, truth)

    def fit(samples, *, steps):
        seen.extend(s["ic"] for s, _ in samples)
        return {"steps": steps}

    def forecast(head, state):
        assert state["ic"] not in seen
        assert head["steps"] == 3
        return {"test": (state["x"], {"reserve": 0.0, "onset_stopped": True})}

    monkeypatch.setattr(control, "_case", build)
    monkeypatch.setattr(control, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(model, "fit", fit)
    monkeypatch.setattr(model, "predict_all", forecast)
    monkeypatch.setattr(model, "MODES", ("test",))
    options = {"start": 245, "count": 3, "dimension": 8, "steps": 3, "workers": 2}
    control.run(tmp_path, **options)
    assert seen == [16, 16, 17, 17, 18, 18, 19, 19]
    result = json.loads((tmp_path / "activation_245" / "summary.json").read_text())
    assert result["schema"] == "synthetic-activation-control-v1"
    assert result["aggregate"]["test"]["fields"] == 6
    assert not result["full_release_passed"]
    with pytest.raises(ValueError, match="empty"):
        control.run(tmp_path, **options)
    with pytest.raises(ValueError, match="fresh"):
        control.run(tmp_path, **{**options, "start": 16})


def test_weight_screen(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reuse a single input ledger and freeze the network design manifest."""
    from . import island_event_sweep as sweep

    s, c = _inputs(70611)
    state = sweep._AllEmitters.prepare(s, c)
    assert "event03" not in state
    assert "chord" not in state
    # Exercise all layouts with very short fits.
    settings = {k: (*v[:3], 2, v[-1]) for k, v in sweep.DESIGNS.items()}
    monkeypatch.setattr(sweep, "DESIGNS", settings)
    head = json.loads(json.dumps(sweep.fit([(state, state["eventAll"])])))
    out = sweep.predict_all(head, state)
    assert tuple(out) == sweep.MODES
    for _x, audit in out.values():
        assert audit["relative_photon_residual"] < 1e-10
        assert audit["proposal_reserve"] == state["eventAll_ledger"]["exit_per_H"]
    head["designs"]["wideNet"][0] += 1
    with pytest.raises(ValueError, match="weight"):
        sweep.predict_all(head, state)


def test_activation_panel_design() -> None:
    """Keep known diagnostics distinct from newly generated ICs."""
    train, cases = control.control._activation_pairs(120, 12)
    assert len(train) == 8
    assert len(cases) == 24
    assert cases[0] == (120, -1, 0.92)
    assert cases[-1] == (131, 1, 0.98)
    assert {k[0] for k in train}.isdisjoint(k[0] for k in cases)
