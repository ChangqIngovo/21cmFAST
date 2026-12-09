"""Validation selection and blind-prediction accounting for the late island study."""

import json
from pathlib import Path

import numpy as np
import pytest

from . import island_study_report as study


def _row(slope: str, passes: bool, matches: int) -> dict:
    return {
        "seed": 1,
        "slope": slope,
        "variant": "frozen",
        "score": {
            "mask": {"pass_95pct": passes},
            "mae": 0.001,
            "predicted_xhi_volume": 0.1,
            "teacher_xhi_volume": 0.1,
            "power": {"both_primary_power_pass_5pct": passes},
            "islands": {
                "teacher_islands": 10,
                "predicted_islands": 10,
                "matched_iou_gt_half": matches,
                "stable_teacher_islands": 8,
                "stable_teacher_islands_recovered": min(8, matches),
                "false_islands": 10 - matches,
            },
        },
        "audit": {"relative_photon_residual": 1e-16},
    }


def test_validation_selection() -> None:
    """Preserve the frozen control on ties and report a failed numeric target."""

    def group(ok: bool, matches: int) -> dict:
        return study._aggregate([_row(s, ok, matches) for s in ("falling", "rising")])

    scores = dict.fromkeys(study.emulator.VARIANTS, group(False, 3))
    scores.update(uniform=group(True, 6), island_weighted=group(True, 8))
    assert study.select_variant(scores) == "island_weighted"
    assert scores["uniform"]["paired_volume_response_pp"][0]["delta_pp"] == 0.0
    assert study.select_variant(dict.fromkeys(scores, scores["frozen"])) == "frozen"
    assert not scores["frozen"]["all_numeric_targets_met"]


def test_cached_frozen_reuse(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reusing a frozen prediction requires the same source, capacity and field checksum."""
    cube = np.ones((16,) * 3)
    calls = []

    def run(s: np.ndarray, c: np.ndarray, **kwargs: object) -> tuple:
        calls.append(s.shape)
        return np.full_like(c, 0.25), 3.0

    monkeypatch.setattr(study.emulator, "frozen", run)
    path = tmp_path / "predict.npz"
    first, _ = study._cached_frozen(path, cube, cube, 1)
    second, _ = study._cached_frozen(path, cube, cube, 1)
    np.testing.assert_array_equal(first, second)
    assert len(calls) == 1
    study._cached_frozen(path, 2 * cube, cube, 1)
    assert len(calls) == 2


def test_selection_before_blind(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Fix both model and validation decision before looking at blind predictions."""
    checked = []
    from . import island_study_text

    monkeypatch.setattr(island_study_text, "write_results", lambda *_: None)
    monkeypatch.setattr(study, "_focus_forecasts", lambda *_: {})
    monkeypatch.setattr(
        study, "write_convergence", lambda *_: {"complete": True, "focus": {}}
    )
    monkeypatch.setattr(study, "audit_prospective_splits", lambda *_: {})
    monkeypatch.setattr(study, "_samples", lambda *_: iter(()))
    monkeypatch.setattr(
        study.emulator,
        "fit",
        lambda _: {"training_seeds": sorted(study.SPLITS["train"])},
    )

    def evaluate(
        work: Path, split: str, model: dict, variants: tuple, threads: int
    ) -> list:
        checked.append(split)
        if split == "blind":
            lock = json.loads((work / "study_model.json").read_text())
            assert lock["selected_variant"] == "uniform"
            assert variants == ("frozen", "uniform")
        return [
            dict(_row(s, v != "frozen", 8 if v != "frozen" else 3), variant=v)
            for v in variants
            for s in ("falling", "rising")
        ]

    monkeypatch.setattr(study, "_evaluate", evaluate)
    study.run_study_report(tmp_path, tmp_path / "angular")
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert checked == ["validation", "blind"]
    assert summary["complete"]
    assert summary["selected_variant"] == "uniform"
    assert summary["blind_numeric_targets_met"]
