"""Regression cases for the native gated spatial emulator."""

import json
import os
import shutil
from pathlib import Path

import numpy as np
import pytest

from . import island_distilled_emulator as native
from . import island_visibility_emulator as spatial


def test_doubled_convolution_matches_periodic_stencil() -> None:
    """Verify every product in the upstream convolution, including wrapped cells."""
    rng = np.random.default_rng(3804)
    field = rng.uniform(size=(5, 5, 5, 2))
    gate = rng.uniform(0.1, 0.9, size=field.shape)
    d = (2, -1, 1)
    for sign in (-1, 1):
        expected = np.zeros_like(field)
        product = np.ones_like(field)
        for i in range(1, 9):
            moved = tuple(sign * i * t for t in d)
            expected += product * np.roll(field, moved, axis=(0, 1, 2))
            product *= np.roll(gate, moved, axis=(0, 1, 2))
        np.testing.assert_allclose(
            spatial._gated_sum(field, gate, d, sign), expected, atol=2e-15, rtol=2e-15
        )


def test_fit_mass_translation_and_invalid_labels(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The fitted package redistributes neutral mass identically under periodic translations."""
    rng = np.random.default_rng(7908)
    c = rng.uniform(0.8, 1.2, size=(5, 5, 5))
    s = 0.2 * rng.uniform(size=c.shape)

    def forecasts(model, source, capacity, **cfg):
        neutral = 1 - source / capacity
        return neutral, {"predicted_unabsorbed": 0.0}

    monkeypatch.setattr(native, "predict", forecasts)
    parent = native.package_model({}, {})
    cfg = {"redshift": 6.5, "box_len": 10.0, "periods": 8}

    # The parent assigns the local absorption limit; a controlled offset in
    # both neutral and ionized components creates labelled interior points.
    def interior(model, source, capacity, **cfg):
        neutral, _ = forecasts(model, source, capacity, **cfg)
        return neutral * 0.6, {"predicted_unabsorbed": 0.0}

    monkeypatch.setattr(native, "predict", interior)
    row = {
        "s": s,
        "c": c,
        "xhi": np.clip(0.6 * (1 - s / c) + 0.1 * np.roll(s, 1, axis=0), 0, 1),
        "seed": 17,
        **cfg,
    }
    model = spatial.fit(parent, [row])
    f, info = spatial.predict(model, s, c, **cfg)
    rolled, _ = spatial.predict(
        model, np.roll(s, 2, axis=1), np.roll(c, 2, axis=1), **cfg
    )
    np.testing.assert_allclose(np.roll(f, 2, axis=1), rolled, atol=2e-6, rtol=0)
    assert info["mass_xhi"] == pytest.approx(
        np.average(0.6 * (1 - s / c), weights=c), abs=2e-12
    )
    assert np.all((f >= 0) & (f <= 1))
    with pytest.raises(ValueError, match="Calibration target"):
        spatial.fit(parent, [{**row, "xhi": np.ones((3, 3))}])


def test_zero_emission_cli_round_trip_and_integrity(tmp_path: Path) -> None:
    """The portable JSON forecast can run on only native arrays."""
    parent = native.package_model({}, {})
    payload = {
        "schema": spatial._SCHEMA,
        "parent": parent,
        "head": {},
        "training_seeds": [19],
    }
    model = {**payload, "sha256": native._digest(payload)}
    weights = tmp_path / "weights.json"
    spatial.save(weights, model)
    cube = np.ones((4, 4, 4))
    src = tmp_path / "in.npz"
    out = tmp_path / "out.npz"
    np.savez(src, s=np.zeros_like(cube), c=cube)
    spatial.main(
        [
            "predict",
            "--model",
            str(weights),
            "--input",
            str(src),
            "--output",
            str(out),
            "--redshift",
            "20",
            "--box-len",
            "8",
        ]
    )
    with np.load(out, allow_pickle=False) as ans:
        np.testing.assert_array_equal(ans["xHI"], cube)
        assert json.loads(str(ans["diagnostics"]))["relative_photon_residual"] == 0
    altered = spatial.load(weights)
    altered["training_seeds"].append(999)
    weights.write_text(json.dumps(altered))
    with pytest.raises(ValueError, match="checkpoint"):
        spatial.load(weights)


def test_threaded_stencil_matches_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    """Compile the optional implementation and check tiling, signs and worker independence."""
    if shutil.which(os.environ.get("CXX", "c++")) is None:
        pytest.skip("An OpenMP C++ compiler is needed for the optional backend test")
    rng = np.random.default_rng(8847)
    c = rng.uniform(0.6, 1.4, size=(7, 7, 7))
    s = rng.exponential(0.6, size=c.shape)
    prior = np.maximum(0, 1 - s / c) * rng.uniform(0.05, 1, size=c.shape)
    monkeypatch.delenv("PC_VISIBILITY_NATIVE_THREADS", raising=False)
    reference = spatial._context(s, c, prior, 6.5, 14.0, 8)[0]
    for workers in (1, 3):
        monkeypatch.setenv("PC_VISIBILITY_NATIVE_THREADS", str(workers))
        current = spatial._context(s, c, prior, 6.5, 14.0, 8)[0]
        np.testing.assert_allclose(current, reference, rtol=2e-7, atol=5e-7)
    monkeypatch.setenv("PC_VISIBILITY_NATIVE_THREADS", "-1")
    with pytest.raises(ValueError, match="non-negative"):
        spatial._context(s, c, prior, 6.5, 14.0, 8)
