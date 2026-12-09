"""Verify front-residual provenance and the native-only Gadi calibration inputs."""

import json
from pathlib import Path

import numpy as np
import pytest

from . import island_front_path_model as front
from . import island_monotone_surrogate as mono
from . import island_transport_surrogate as transport
from .final_teacher_check import _checksum


def test_front_changes_spatial_distribution_with_fixed_inventory():
    """A fitted readout can alter the interface while retaining dose monotonicity and the ledger."""
    rng = np.random.default_rng(31091)
    c = rng.uniform(0.6, 1.4, (8,) * 3)
    s = rng.poisson(0.3, c.shape).astype(float)
    s *= 0.87 * c.sum() / s.sum()
    reference = transport.transport_features(s, c, directions=96)["xhi"]
    m = mono.fit(
        [(18, s, c, None, None, reference, reference)],
        training_seeds=[18],
        directions=96,
        box_len=16.0,
    )
    geometry = {"box_len": 16.0, "periods": 12}
    old = mono.prepare(m, s, c, retain_front=True, **geometry)
    history, ref, upper, per = old["front_context"]
    assert history.shape[1:] == c.shape
    assert len(history) > ref + 2
    assert upper.shape == c.shape
    assert per > 0
    overlay = {"schema": front.front.SCHEMA, "coefficients": [0.01, *[0.0] * 22]}
    new = mono.prepare({**m, "front_calibration": overlay}, s, c, **geometry)
    baseline, before = mono.from_prepared(old)
    corrected, after = mono.from_prepared(new)
    assert np.max(np.abs(baseline - corrected)) > 1e-5
    assert after["predicted_unabsorbed"] == before["predicted_unabsorbed"]
    np.testing.assert_allclose(np.sum(c * corrected), np.sum(c * baseline), atol=4e-12)
    previous, _ = mono.from_prepared(new, 0.98)
    assert np.max(corrected - previous) <= 1e-11


def test_calibrate_gadi_uses_unique_native_seed_arm_pairs(tmp_path, monkeypatch):
    """Train each arm on its verified 1536 field and bind the coefficients to that parent."""
    work = tmp_path / "parent"
    work.mkdir()
    seeds = sorted(front.SPLITS["train"])
    model = {
        "shape": [128] * 3,
        "training_seeds": seeds,
        "box_len": 256.0,
        "redshift": front.data.LATE,
    }
    bundle = {
        "name": "monotone_surrogate",
        "model": model,
        "candidate_fit_sha256": "fit",
        "model_sha256": _checksum(model),
        "bundle_sha256": "selection",
        "training_commit": work.name,
        "parent_schema": "island-fluence-v3-gadi",
        "extended_source_sha256": "extension",
    }
    chosen = []

    def load(_selection, *, candidate):
        chosen.append(candidate)
        return bundle

    monkeypatch.setattr(front.parent, "load_bundle", load)
    requested = []
    s = np.linspace(0.4, 1.5, 8).reshape((2,) * 3)
    c = np.ones_like(s)

    def load_input(_study, _work, seed, z, arm):
        requested.append((seed, arm, z))
        return {"s": s, "c": c}, f"native-{seed}-{arm}", f"ic-{seed}"

    monkeypatch.setattr(front.data, "inputs", load_input)
    fine = np.clip(1.05 - s, 0, 1)

    def label(_study, _work, seed, z, arm, order, native, sha, ic):
        assert order == 1536
        assert seed in seeds
        assert z == front.data.LATE
        assert native["s"] is s
        assert (sha, ic) == (f"native-{seed}-{arm}", f"ic-{seed}")
        return fine, 0.0

    monkeypatch.setattr(front.data, "reference", label)

    def prepare(_model, _s, _c, **kwargs):
        assert kwargs["retain_front"]
        assert kwargs["periods"] == 8
        history = np.stack([np.clip(1.3 - t * s, 0, 1) for t in np.linspace(0.2, 1, 7)])
        return {"front_context": (history, 3, c, 64)}

    monkeypatch.setattr(mono, "prepare", prepare)
    monkeypatch.setattr(mono, "from_prepared", lambda p: (fine + 0.001, {}))
    calibration = tmp_path / "front.json"
    front.fit_gadi(
        "selection", Path("study"), work, calibration, candidate=bundle["name"]
    )
    revised = front.attach(bundle, calibration)
    receipts = json.loads(calibration.read_text())
    assert requested == [
        (seed, arm, front.data.LATE) for seed in seeds for arm in front.data.ARMS
    ]
    assert len(receipts["training"]) == len(seeds) * len(front.data.ARMS)
    assert chosen == ["monotone_surrogate"]
    assert revised["model_sha256"] != bundle["model_sha256"]
    assert revised["front_training_seeds"] == seeds
    with pytest.raises(ValueError, match="parent"):
        front.attach({**bundle, "bundle_sha256": "different"}, calibration)
    # A pilot refit with the same registered model can be identified independently.
    pilot = {**bundle, "parent_schema": "island-fluence-v3"}
    with pytest.raises(ValueError, match="independent receipt"):
        front.attach(pilot, calibration)
    replay = front.attach(pilot, calibration, expected_front_sha256=receipts["sha256"])
    assert replay["front_calibration_origin"] == "regenerated_pilot"
    with pytest.raises(ValueError, match="Unexpected front calibration receipt"):
        front.attach(pilot, calibration, expected_front_sha256="wrong")
    damaged = {**receipts["model"], "ridge": -1.0}
    calibration.write_text(json.dumps({**receipts, "model": damaged}))
    with pytest.raises(ValueError, match="checksum"):
        front.attach(bundle, calibration)
