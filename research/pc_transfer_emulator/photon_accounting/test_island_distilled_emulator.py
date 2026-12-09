"""Verify the packaged two-head surrogate independently of model training."""

import json
from pathlib import Path

import numpy as np
import pytest

from . import island_distilled_emulator as emulator


def test_checkpoint_detects_changed_weights(tmp_path: Path) -> None:
    """Detect edits to learned parameters after training."""
    model = emulator.package_model({"w": [0.4]}, {"intercept": 0.1})
    path = tmp_path / "weights.json"
    emulator.save(path, model)
    assert emulator.load(path) == model
    changed = json.loads(path.read_text())
    changed["field"]["w"] = [0.3]
    path.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="checksum"):
        emulator.load(path)


@pytest.mark.parametrize(
    ("source_ratio", "remaining", "neutral"),
    [(0.0, 0.0, 1.0), (0.8, 0.02, 0.22), (1.2, 0.2, 0.0), (1.2, 0.23, 0.03)],
)
def test_field_and_inventory_use_same_budget(
    monkeypatch: pytest.MonkeyPatch,
    source_ratio: float,
    remaining: float,
    neutral: float,
) -> None:
    """Reconcile both fields and counts across physical endpoint cases."""
    cube = np.ones((4, 4, 4))
    model = emulator.package_model({}, {})
    monkeypatch.setattr(emulator, "_reserve", lambda *a, **kw: remaining)
    monkeypatch.setattr(
        emulator,
        "_field",
        lambda model, s, c, *, target_mass, **kw: np.full_like(c, target_mass),
    )
    xhi, audit = emulator.predict(
        model, cube * source_ratio, cube, redshift=6.5, box_len=8
    )
    np.testing.assert_allclose(xhi, neutral, atol=1e-15, rtol=0)
    assert audit["unabsorbed_per_H"] == pytest.approx(remaining, abs=1e-15)
    assert audit["predicted_unabsorbed"] == pytest.approx(remaining * 64, abs=1e-14)
    assert audit["relative_photon_residual"] < 1e-14


def test_inconsistent_head_cannot_claim_conservation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Reject a nonconserving spatial or inventory forecast."""
    cube = np.ones((3, 3, 3))
    model = emulator.package_model({}, {})
    monkeypatch.setattr(emulator, "_reserve", lambda *a, **kw: 0.0)
    monkeypatch.setattr(emulator, "_field", lambda *a, **kw: cube.copy())
    with pytest.raises(ValueError, match="inventory"):
        emulator.predict(model, cube * 0.8, cube, redshift=6, box_len=8)
    monkeypatch.setattr(emulator, "_reserve", lambda *a, **kw: -0.1)
    with pytest.raises(ValueError, match="unabsorbed"):
        emulator.predict(model, cube * 0.8, cube, redshift=6, box_len=8)


def test_zero_emission_cli_requires_only_native_arrays(tmp_path: Path) -> None:
    """Verify real NPZ I/O using the zero-source physical endpoint."""
    path = tmp_path / "ckpt.json"
    emulator.save(path, emulator.package_model({}, {}))
    cube = np.ones((3, 3, 3))
    native = tmp_path / "native.npz"
    np.savez(native, s=0 * cube, c=cube)
    output = tmp_path / "forecast.npz"
    emulator.main(
        [
            "--model",
            str(path),
            "--input",
            str(native),
            "--output",
            str(output),
            "--box-len",
            "6",
            "--redshift",
            "20",
        ]
    )
    with np.load(output, allow_pickle=False) as forecasts:
        np.testing.assert_equal(forecasts["xHI"], cube)
        audit = json.loads(forecasts["diagnostics"].item())
    assert audit["relative_photon_residual"] == 0
    assert audit["model_sha256"] == emulator.load(path)["sha256"]
