"""Check the source-only topology correction and its frozen archive."""

import json
from pathlib import Path

import numpy as np
import pytest

from . import island_bridge_control as control
from . import island_bridge_model as model
from . import island_bridge_verify as verify
from .test_island_ordered_model import _inputs


def test_expanded_training_split() -> None:
    """Keep all paired training ICs outside development and span four yields."""
    assert len(control.TRAINING) == 96
    assert {i for i, _, _ in control.TRAINING} == set(range(16, 64))
    assert {e for i, _, e in control.TRAINING if i >= 28} == {
        0.90,
        0.92,
        control.ENERGY,
        0.98,
    }
    for a, b in zip(control.TRAINING[::2], control.TRAINING[1::2], strict=True):
        assert a[1] == -1
        assert b == (a[0], 1, a[2])


def test_larger_verification_order(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Build each 64³ input view before its 96 and 384 references."""
    weights = tmp_path / "bridge.json"
    weights.write_text(json.dumps({"schema": model.SCHEMA, "training_ics": []}))
    seen = []

    def features(source, capacity):
        assert source.shape == capacity.shape == (64,) * 3
        seen.append("view")
        return {}

    def label(source, capacity, **kwargs):
        assert kwargs["box_len"] == 128.0
        assert kwargs["memory_mib"] == 3700
        seen.append(kwargs["directions"])
        return {"xhi_stages": [capacity]}

    def report(work, head, train, keys, cases, *, readout, schema):
        assert not train
        assert [key[1] for key in keys] == [-1, 1]
        assert len(cases) == 2
        assert readout is verify.Readout
        assert schema == "synthetic-bridge-64-v1"
        seen.append("score")

    monkeypatch.setattr(verify.model, "prepare", features)
    monkeypatch.setattr(verify.control.synthetic.trajectory, "sparse_trajectory", label)
    monkeypatch.setattr(verify.control, "_panel", report)
    verify.larger(weights, tmp_path / "out", ic=480)
    assert seen == ["view", 96, 384, "view", 96, 384, "score"]


def test_detach_tiny_component_bridge() -> None:
    """A marginal grid must not attach a singleton to a large component."""
    x = np.zeros((8,) * 3)
    x[1:4, 1:4, 1:4] = 0.95
    x[5, 2, 2] = 0.95
    x[4, 2, 2] = 0.9005
    head = {
        "topology": {
            "detach_small": 1,
            "detach_large": 16,
            "detach_band": 0.001,
            "singleton_band": 0.0005,
            "support_gap": 0.003,
            "crossing": 0.0005,
        }
    }
    out = model._detach(head, x, {"inputs": (np.ones_like(x), np.ones_like(x))})
    expected = x.copy()
    expected[4, 2, 2] = 0.8995
    np.testing.assert_allclose(out, expected, atol=2.0e-16, rtol=0)


def test_balanced_singleton_uses_two_directional_supports() -> None:
    """Symmetric face support protects a marginal singleton from deletion."""
    x = np.zeros((8,) * 3)
    x[4, 4, 4] = 0.9003
    x[3, 4, 4], x[5, 4, 4] = 0.88, 0.879
    state = {"inputs": (np.ones_like(x), np.ones_like(x))}
    head = {
        "topology": {
            "detach_small": 1,
            "detach_large": 16,
            "detach_band": 0.001,
            "singleton_band": 0.0005,
            "support_gap": 0.003,
            "crossing": 0.0005,
        }
    }
    assert model._balanced_singleton(head, x, state)[4, 4, 4] == x[4, 4, 4]
    x[5, 4, 4] = 0.85
    assert model._balanced_singleton(head, x, state)[4, 4, 4] < 0.9


def test_consensus_singleton_requires_independent_or_directional_rejection() -> None:
    """Do not delete a marginal object that a second graph and its faces support."""
    x = np.zeros((8,) * 3)
    x[4, 4, 4] = 0.9003
    x[3, 4, 4], x[5, 4, 4] = 0.88, 0.84
    alternate = np.zeros_like(x)
    alternate[4, 4, 4] = 0.91
    state = {"inputs": (np.ones_like(x), np.ones_like(x))}
    head = {
        "topology": {
            "detach_small": 1,
            "detach_large": 16,
            "detach_band": 0.001,
            "singleton_band": 0.0005,
            "consensus_gap": 0.05,
            "crossing": 0.0005,
        }
    }
    assert model._consensus_singleton(head, x, alternate, state)[4, 4, 4] > 0.9
    alternate[4, 4, 4] = 0.89
    assert model._consensus_singleton(head, x, alternate, state)[4, 4, 4] < 0.9
    alternate[4, 4, 4] = 0.91
    x[5, 4, 4] = 0.82
    assert model._consensus_singleton(head, x, alternate, state)[4, 4, 4] < 0.9


def test_archived_bridge_is_source_only_and_periodic() -> None:
    """Replay all readouts on a translated field with closed photon ledgers."""
    head = json.loads(Path(__file__).with_name("bridge_32_z65_v3.json").read_text())
    assert head["schema"] == model.SCHEMA
    s, c = _inputs(803)
    result = model.predict_all(head, model.prepare(s, c))
    assert set(result) == set(model.MODES)
    for base in model.BASES:
        np.testing.assert_array_equal(
            result["learned_" + base][0], result["topo_" + base][0]
        )
    for x, audit in result.values():
        assert np.isfinite(x).all()
        assert audit["relative_photon_residual"] < 1.0e-11

    shift = (2, -1, 3)
    shifted = model.predict_all(
        head,
        model.prepare(np.roll(s, shift, (0, 1, 2)), np.roll(c, shift, (0, 1, 2))),
    )
    for name, (x, _) in result.items():
        np.testing.assert_allclose(
            shifted[name][0], np.roll(x, shift, (0, 1, 2)), atol=2.0e-10, rtol=0
        )


def test_singleton_classifier_ablation_replays_without_labels() -> None:
    """The failed expanded-training head is active and still conserves photons."""
    head = json.loads(
        Path(__file__)
        .with_name("bridge_singleton_classifier_ablation.json")
        .read_text()
    )
    assert head["singleton_heads"]["carryAll"]["active"]
    assert not head["singleton_heads"]["carryAllExpanded"]["active"]
    s, c = _inputs(804)
    result = model.predict_all(head, model.prepare(s, c))
    for name in ("learned_carryAll", "learned_carryAllExpanded"):
        x, audit = result[name]
        assert np.isfinite(x).all()
        assert audit["relative_photon_residual"] < 1.0e-11
