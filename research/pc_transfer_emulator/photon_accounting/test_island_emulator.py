"""Check independent budgets, held-out continuous-field predictions and split isolation."""

import json
from pathlib import Path

import numpy as np
import pytest

from . import island_emulator as emu
from .pretraining_audit import SPLITS


def _case(seed: int) -> tuple:
    rng = np.random.default_rng(seed)
    c = rng.uniform(0.9, 1.1, (16,) * 3)
    s = np.full_like(c, 0.2)
    s[::2, ::2] = 4.0
    upper = emu.local_bound(s, c, 6.5, 32.0)
    p = 0.3 * upper
    reserve = float(s.sum() - (c * (1 - p)).sum())
    truth = upper * (0.55 + 0.3 * np.tanh(5 * (c - 1)))
    return seed, s, c, p, reserve, truth, truth.copy()


def test_heldout_emulator() -> None:
    """Fit from two independent training seeds and recover a continuous held-out change."""
    train = SPLITS["train"][:2]
    model = emu.fit((_case(seed) for seed in train), box_len=32.0)
    assert model["training_seeds"] == sorted(train)
    _, s, c, p, reserve, expected, _ = _case(SPLITS["blind"][0])
    for name in emu.VARIANTS:
        field, audit = emu.predict(model, name, s, c, p, reserve, box_len=32.0)
        assert 0 <= field.min() <= field.max() <= 1
        assert audit["relative_photon_residual"] < 1e-10
        assert audit["predicted_unabsorbed"] >= 0
        if name == "frozen":
            np.testing.assert_array_equal(field, p)
        else:
            assert np.abs(field - expected).mean() < 0.5 * np.abs(p - expected).mean()
    with pytest.raises(ValueError, match="budget"):
        emu.predict(model, "island_weighted", s, c, p, reserve + 5, box_len=32.0)
    with pytest.raises(ValueError, match="geometry"):
        emu.predict(model, "island_weighted", s, c, p, reserve, box_len=64.0)
    with pytest.raises(ValueError, match="training seed"):
        emu.fit([_case(SPLITS["validation"][0])], box_len=32.0)


def test_frozen_release_and_zero_sources() -> None:
    """The native-only frozen release has the exact unilluminated physical limit."""
    c = np.ones((16,) * 3)
    s = np.zeros_like(c)
    field, reserve = emu.frozen(s, c, box_len=32.0)
    assert reserve == 0
    np.testing.assert_array_equal(field, np.ones_like(c))
    model = emu.fit([_case(SPLITS["train"][0])], box_len=32.0)
    candidate, audit = emu.predict(model, "uniform", s, c, field, reserve, box_len=32.0)
    np.testing.assert_array_equal(candidate, field)
    assert audit["relative_photon_residual"] == 0.0


def test_serve_selected_model(tmp_path: Path) -> None:
    """Serve a selected continuous model from only two native grids."""
    model = emu.fit([_case(SPLITS["train"][0])], box_len=32.0)
    path, native, output = (
        tmp_path / key for key in ("bundle.json", "native.npz", "out.npz")
    )
    path.write_text(
        json.dumps({"commit": "test", "selected_variant": "uniform", "model": model})
    )
    c = np.ones((16,) * 3)
    np.savez(native, s=c * 0.25, c=c)
    emu.serve(path, native, output)
    with np.load(output, allow_pickle=False) as result:
        report = json.loads(str(result["audit"]))
        assert report["variant"] == "uniform"
        assert report["relative_photon_residual"] < 1e-10
        np.testing.assert_allclose(result["xHI"], 0.75, atol=1e-10)
    with pytest.raises(FileExistsError):
        emu.serve(path, native, output)
    np.savez(native, s=c * 0.25, c=c, redshift=7.5)
    with pytest.raises(ValueError, match="redshift"):
        emu.serve(path, native, tmp_path / "wrong.npz")


def test_object_balancing_qualifies_small_islands_and_false_detections() -> None:
    """Include angularly confirmed small objects, their shells and robust false positives."""
    ref = np.zeros((24,) * 3)
    ref[[0, 23], 1, 1] = 0.99
    ref[5:9, 5:9, 5:9] = 0.99
    check = ref.copy()
    ref[14, 14, 14] = 0.99
    frozen = np.zeros_like(ref)
    frozen[18, 18, 18] = 0.99
    weighted = emu._object_emphasis(frozen, ref, check)
    assert weighted[0, 1, 1] == weighted[23, 1, 1] == 8.0
    assert weighted[0, 2, 1] == 4.0
    assert weighted[5, 5, 5] == pytest.approx(np.sqrt(2))
    assert weighted[14, 14, 14] == 0.0
    assert weighted[18, 18, 18] == 8.0
    assert weighted[12, 3, 3] == 0.0
