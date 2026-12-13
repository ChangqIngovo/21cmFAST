"""Verify absorption debits on deferred rays, before any neural correction."""

import numpy as np
import pytest

from . import island_event as event
from .test_island_event import _check
from .test_island_ordered_model import _inputs


@pytest.mark.parametrize("limit", [None, 0.03, 2.0])
@pytest.mark.parametrize("flux", [0.62, 0.98, 1.3])
def test_carry_budget(limit: float | None, flux: float) -> None:
    """The next interval pays at most its available fluence, even at high yield."""
    s, c = _inputs(8821)
    s = s + 0.01 * c
    s *= flux * c.sum() / s.sum()
    args = {"min_fraction": 0, "weak_limit": limit, "carry": True}
    x, a = event.encode(s, c, **args)
    _check(s, c, x, a)
    assert a["carry_sites"] <= a["activated"]
    assert 0 <= a["carry_per_H"] <= flux
    assert 0 <= a["max_next_fraction"] <= 0.99 + 1e-12
    if flux > 0.9:
        assert a["carry_sites"] > 0
        assert a["carry_per_H"] > 0
    shifted = (np.roll(4 * v, 3, axis=0) for v in (s, c))
    y, b = event.encode(*shifted, **args)
    np.testing.assert_allclose(y, np.roll(x, 3, axis=0), atol=2e-10, rtol=0)
    assert a["exit_per_H"] == pytest.approx(b["exit_per_H"], abs=1e-11)


def test_no_future_charge() -> None:
    """A first activation in the last interval cannot borrow from the future."""
    c = np.ones((8,) * 3)
    s = 1.001 * c
    x, a = event.encode(s, c, min_fraction=0, carry=True)
    y, b = event.encode(s, c, min_fraction=0)
    _check(s, c, x, a)
    np.testing.assert_array_equal(x, y)
    assert a["carry_per_H"] == b["carry_per_H"] == 0
    assert a["carry_sites"] == b["carry_sites"] == 0


def test_variants() -> None:
    """Every ablation keeps a closed raw ledger."""
    s, c = _inputs(692)
    for leak in ("none", "asymptotic", "finite"):
        for tail in (True, False):
            x, a = event.encode(s, c, min_fraction=0, leakage=leak, resolve_all=tail)
            _check(s, c, x, a)
            assert a["carry_per_H"] == 0
    for kw in ({"carry": 1}, {"leakage": "wrong"}, {"resolve_all": 0}):
        with pytest.raises(ValueError, match="closure"):
            event.encode(s, c, **kw)


@pytest.mark.parametrize("carry", [True, False])
def test_snapshot_shift(carry: bool) -> None:
    """Regression for late activation changing when the periodic origin moves."""
    s, c = _inputs(8821)
    s += 0.01 * c
    s *= 0.98 * c.sum() / s.sum()
    options = {"min_fraction": 0.0, "carry": carry, "freeze_incoming": True}
    x, a = event.encode(s, c, **options)
    assert a["freeze_incoming"]
    for axis in range(3):
        y, b = event.encode(np.roll(s, 3, axis), np.roll(c, 3, axis), **options)
        np.testing.assert_allclose(np.roll(x, 3, axis), y, atol=2.0e-10, rtol=0.0)
        assert a["exit_per_H"] == pytest.approx(b["exit_per_H"], abs=1.0e-11)


def test_nested_split() -> None:
    """Extra ICs bracket the core energy and stay outside both scored panels."""
    from . import island_carry_control as ctl

    groups = ctl.panels(346, 6)
    assert [len(g) for g in groups] == [8, 16, 24, 12]
    assert len({i for group in groups for i, _, _ in group}) == 30
    for g in groups:
        assert [(i, 1, e) for i, _, e in g[::2]] == g[1::2]
    assert {e for _, _, e in groups[1]} == {0.92, 0.98}
    with pytest.raises(ValueError, match="fresh"):
        ctl.panels(124, 6)


def test_carry_readout(monkeypatch: pytest.MonkeyPatch) -> None:
    """Reproduce standalone and shared forecasts with the same frozen heads."""
    import json
    from pathlib import Path

    from . import island_carry_control as ctl

    model = ctl.model
    a, b = _inputs(541)
    c, d = _inputs(612)
    core = model.prepare(a, b, modes=model.TRAINED)
    more = model.prepare(c, d, modes=model.TRAINED)
    previous = json.loads(
        Path(__file__).with_name("activation_32_z65.json").read_text()
    )
    head = ctl.fit(
        [(core, (a, b, core["carryAll"]))], [(more, (c, d, more["carryAll"]))], steps=2
    )
    head = json.loads(json.dumps(head))
    assert head["heads"]["frozen"] == previous["eventAll"]
    s, h = _inputs(613)
    state = ctl._Views.prepare(s, h)
    forecasts = ctl.Readout.predict_all(head, state)
    assert set(forecasts) == set(ctl.Readout.MODES)
    for x, audit in forecasts.values():
        assert audit["relative_photon_residual"] < 1e-11
        assert np.all((x >= 0) & (x <= 1))
    calls = []
    original = event.encode

    def traced(s, c, **kwargs):
        calls.append(kwargs)
        return original(s, c, **kwargs)

    monkeypatch.setattr(event, "encode", traced)
    for k in ("carry030", "carry030Expanded", "startAllTransfer", "carryAllSmall"):
        x, audit = model.predict(head, s, h, mode=k)
        np.testing.assert_array_equal(x, forecasts[k][0])
        assert audit == forecasts[k][1]
        assert audit["proposal_reserve"] == audit["activation"]["exit_per_H"]
    assert len(calls) == 4
    assert calls[1] == {"min_fraction": 0.0, "weak_limit": 0.03, "carry": True}
    state["carryAll_ledger"]["carry"] = False
    with pytest.raises(ValueError, match="closure"):
        model.predict_all(head, state)


@pytest.mark.parametrize("seed", [95, 96, 109])
def test_optical_taper(seed: int) -> None:
    """A tiny change in transmission must not expose an entire future link."""
    s, c = _inputs(seed)
    s += 0.012 * c
    s *= (0.87, 0.95, 0.98, 1.02)[seed % 4] * c.sum() / s.sum()
    shift = (seed % 7 + 1, -3, 2)
    x, a = event.encode(s, c, min_fraction=0, carry=True)
    y, b = event.encode(
        *(np.roll(v * 4, shift, (0, 1, 2)) for v in (s, c)), min_fraction=0, carry=True
    )
    np.testing.assert_allclose(y, np.roll(x, shift, (0, 1, 2)), rtol=0, atol=2.0e-10)
    assert a["exit_per_H"] == pytest.approx(b["exit_per_H"], abs=1.0e-11)
    _check(s, c, x, a)


def test_stress_panel(tmp_path) -> None:
    """Only unseen extrapolation ICs are allowed when a recorded split is available."""
    import json

    from . import island_carry_stress as stress

    panel = stress.panel(352, 6)
    assert len(panel) == 12
    assert {e for _, _, e in panel} == {0.84, 0.90, 0.995}
    assert [(i, 1, e) for i, _, e in panel[::2]] == panel[1::2]
    weights = tmp_path / "carry.json"
    weights.write_text(
        json.dumps(
            {
                "schema": stress.main.model.SCHEMA,
                "directSmall": {},
                "directExpanded": {},
            }
        )
    )
    (tmp_path / "split.json").write_text(json.dumps({"external": panel}))
    with pytest.raises(ValueError, match="earlier study"):
        stress.run(weights, tmp_path / "out", start=352, count=6, workers=1)


def test_larger_order(monkeypatch: pytest.MonkeyPatch, tmp_path) -> None:
    """Compute only input features, then get both references for each arm."""
    import json

    from . import island_carry_stress as stress

    h = tmp_path / "graph.json"
    h.write_text(json.dumps({"schema": stress.main.model.SCHEMA}))
    seen = []

    def features(s, c, *, modes):
        assert modes == stress.Larger.MODES
        assert s.shape == c.shape == (64,) * 3
        seen.append("view")
        return {}

    def label(s, c, **kw):
        assert kw["box_len"] == 128.0
        assert kw["memory_mib"] == 3700
        seen.append(kw["directions"])
        return {"xhi_stages": [c]}

    def report(work, head, train, keys, cases, *, readout, schema):
        assert len(train) == 24
        assert [k[1] for k in keys] == [-1, 1]
        assert readout is stress.Larger
        assert len(cases) == 2
        assert schema == "synthetic-carry-64-v1"
        seen.append("score")

    monkeypatch.setattr(stress.main.model, "prepare", features)
    monkeypatch.setattr(
        stress.main.control.synthetic.trajectory, "sparse_trajectory", label
    )
    monkeypatch.setattr(stress.main.control, "_panel", report)
    stress.larger(h, tmp_path / "out", ic=320)
    assert seen == ["view", 96, 384, "view", 96, 384, "score"]


def test_archived_graph_heads() -> None:
    """The compact archive supports every graph mode without training files."""
    import json
    from pathlib import Path

    from . import island_carry_control as ctl

    path = Path(__file__).with_name("carry_32_z65_v1.json")
    head = json.loads(path.read_text())
    core, extra, _, _ = ctl.panels(346, 6)
    assert head["small_ics"] == [list(item) for item in core]
    assert head["added_ics"] == [list(item) for item in extra]
    frozen = json.loads(path.with_name("activation_32_z65.json").read_text())
    assert head["heads"]["frozen"] == frozen["eventAll"]
    s, c = _inputs(739)
    results = ctl.model.predict_all(head, ctl.model.prepare(s, c))
    assert set(results) == set(ctl.model.MODES)
    for x, audit in results.values():
        assert np.isfinite(x).all()
        assert audit["relative_photon_residual"] < 1.0e-11
