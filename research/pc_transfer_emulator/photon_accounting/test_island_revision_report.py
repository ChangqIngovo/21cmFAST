"""Verify the revision's parent integrity, blind ordering and field-level summaries."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from . import island_revision_report as rev
from .island_study_report import _cached_frozen


def test_readonly_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Re-use a valid parent cache and send misses to a separate output directory."""
    from . import island_emulator

    cube = np.ones((3, 3, 3))
    calls = []

    def predict(s: np.ndarray, c: np.ndarray, **kwargs: object) -> tuple:
        calls.append(True)
        return np.zeros_like(c), 0.0

    monkeypatch.setattr(island_emulator, "frozen", predict)
    old, new = tmp_path / "parent" / "field.npz", tmp_path / "revision" / "field.npz"
    _cached_frozen(old, cube, cube, 1)
    fingerprint = hashlib.sha256(old.read_bytes()).hexdigest()
    _cached_frozen(new, cube, cube, 1, read_only=old)
    assert len(calls) == 1
    assert not new.exists()
    _cached_frozen(new, 2 * cube, cube, 1, read_only=old)
    assert len(calls) == 2
    assert new.is_file()
    assert hashlib.sha256(old.read_bytes()).hexdigest() == fingerprint


def test_metrics_identify_incomplete_power() -> None:
    """An undefined shell must not disappear from pooled model-choice metrics."""
    field = np.ones((16,) * 3) * 0.5
    score = rev.score_fields(field, field, field, np.ones_like(field))
    rows = [
        {
            "seed": 9,
            "slope": slope,
            "score": score,
            "audit": {"relative_photon_residual": 0.0},
        }
        for slope in rev.SLOPES
    ]
    stats = rev._aggregate(rows)
    assert stats["valid_budget"]
    assert stats["max_raw_power_error"] is None
    assert stats["stable_total"] == 0
    assert stats["mae"] == 0.0


def test_parent_bundle_integrity(tmp_path: Path) -> None:
    """The forecast must use the parent's original validation-selected weights."""
    model = {"baseline_sha256": rev.legacy.FROZEN_SHA256, "shape": [16] * 3}
    parent = {"selected_variant": "frozen", "model": model, "commit": tmp_path.name}
    rev.write(tmp_path / "study_model.json", parent)
    rev.write(
        tmp_path / "summary.json",
        {
            "complete": True,
            "split_seeds": {
                s: list(rev.SPLITS[s])
                for s in rev.SPLITS
                if s in ("train", "validation", "blind")
            },
            "selected_variant": "frozen",
            "model_sha256": rev._checksum(model),
            "study_bundle_sha256": hashlib.sha256(
                (tmp_path / "study_model.json").read_bytes()
            ).hexdigest(),
        },
    )
    assert rev._parent(tmp_path)["model"] == model
    parent["model"]["shape"] = [32] * 3
    rev.write(tmp_path / "study_model.json", parent)
    with pytest.raises(ValueError, match="parent"):
        rev._parent(tmp_path)


def test_lock_precedes_blind(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Both old controls and the locked new model get four held-out comparisons."""
    study, out = tmp_path / "parent", tmp_path / "revision"
    sample = {"shape": [3] * 3}
    visit = []
    baseline = "uniform"
    selected = "bounded_front"
    monkeypatch.setattr(
        rev, "_parent", lambda *_: {"selected_variant": baseline, "model": sample}
    )
    monkeypatch.setattr(
        rev, "_fit_models", lambda *_: dict.fromkeys(rev.CANDIDATES, sample)
    )
    monkeypatch.setattr(rev, "_markdown", lambda *_: None)
    monkeypatch.setattr(rev, "_focus", lambda *_: {"regions": {}})
    monkeypatch.setattr(rev, "audit_prospective_splits", lambda *_, **kwargs: {})
    monkeypatch.setattr(rev, "choose", lambda *args, **kwargs: selected)
    monkeypatch.setattr(
        rev, "compare", lambda *args, **kwargs: {"promotion_passed": False}
    )

    def eval_split(
        study: Path, output: Path, split: str, models: dict, threads: int
    ) -> tuple:
        visit.append(split)
        if split == "blind":
            assert list(models) == ["frozen", baseline, selected]
            bundle = json.loads((output / "forecast_model.json").read_text())
            assert bundle["selected_variant"] == selected
            assert (output / "validation.json").is_file()
        return [], {name: {"all_numeric_targets_met": False} for name in models}

    monkeypatch.setattr(rev, "_evaluate", eval_split)
    rev.run_report(study, out, 1)
    assert visit == ["validation", "blind"]
    summary = json.loads((out / "summary.json").read_text())
    assert summary["complete"]
    assert not summary["promotion_passed"]


def test_native_forecast_uses_bundle_geometry(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A published auxiliary bundle forecasts from s and c without a transport archive."""
    native, output, bundle = (
        tmp_path / n for n in ("native.npz", "output.npz", "weights.json")
    )
    c = np.ones((16,) * 3)
    np.savez(native, s=c, c=c, box_len=32.0, redshift=6.5)
    template = {
        "schema": rev._SCHEMA,
        "revision_commit": "example",
        "box_len": 32.0,
        "redshift": 6.5,
        "shape": list(c.shape),
        "model": {},
        "previous_model": {},
        "selected_variant": "bounded_front",
        "previous_variant": "uniform",
    }
    rev.write(bundle, rev._signed(template))

    def frozen(
        s: np.ndarray, c: np.ndarray, *, threads: int, **geometry: float
    ) -> tuple:
        assert threads == 2
        assert geometry == {"box_len": 32.0, "redshift": 6.5}
        return np.zeros_like(c), 0.0

    monkeypatch.setattr(rev.legacy, "frozen", frozen)
    rev.serve(bundle, native, output, 2, "frozen")
    with np.load(output) as data:
        np.testing.assert_array_equal(data["xHI"], 0.0)
        assert json.loads(str(data["audit"]))["relative_photon_residual"] == 0.0
    with pytest.raises(FileExistsError):
        rev.serve(bundle, native, output, 2)
    template["checksum"] = "modified"
    rev.write(bundle, template)
    with pytest.raises(ValueError, match="checksum"):
        rev.serve(bundle, native, output, 2)
