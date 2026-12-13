"""Synthetic split, angular label generation and frozen scoring checks."""

import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from . import island_priority_control as control


def test_priority_case(monkeypatch: pytest.MonkeyPatch) -> None:
    """Generate the two references independently from the source-only inputs."""
    calls = []

    def reference(s: np.ndarray, c: np.ndarray, **kwargs: object) -> dict:
        calls.append(kwargs)
        return {"xhi_stages": [None, np.full_like(s, kwargs["directions"] / 400)]}

    monkeypatch.setattr(control.synthetic.trajectory, "sparse_trajectory", reference)
    monkeypatch.setattr(
        control.model, "prepare", lambda s, c: {"energy": s.sum() / c.sum()}
    )
    state, (_, _, coarse, fine) = control._case((125, 1, 0.98))
    assert state["energy"] == pytest.approx(0.98, rel=0, abs=1e-12)
    assert calls == [
        {
            "redshift": 6.5,
            "box_len": 64.0,
            "directions": d,
            "periods": 8,
            "stages": (0, 32),
            "memory_mib": 450,
        }
        for d in (96, 384)
    ]
    np.testing.assert_array_equal(coarse, 0.24)
    np.testing.assert_array_equal(fine, 0.96)


def test_frozen_priority_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Hold both test panels apart from one shared fit and score both arms."""

    def example(key: tuple) -> tuple:
        i, j, _e = key
        x = np.zeros((8,) * 3)
        x[i % 8, j, 2] = 0.98
        cap = np.ones_like(x)
        return {"ic": i, "x": x}, (1 - x, cap, x, x)

    def fit(previous: dict, samples: list) -> dict:
        return {"training": [s["ic"] for s, _ in samples]}

    def predict(head: dict, state: dict) -> dict:
        assert state["ic"] not in head["training"]
        return {"test": (state["x"], {"reserve": 0.0, "onset_stopped": True})}

    monkeypatch.setattr(control, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(control, "_case", example)
    monkeypatch.setattr(control.synthetic.model, "fit", lambda pairs: {})
    monkeypatch.setattr(control.refine, "fit", fit)
    monkeypatch.setattr(control.model, "fit", fit)
    monkeypatch.setattr(control.model, "predict_all", predict)
    monkeypatch.setattr(control.model, "MODES", ("test",))
    control.run(tmp_path, workers=2)
    head = json.loads((tmp_path / "control_model.json").read_text())
    assert head["training"] == [16, 16, 17, 17, 18, 18, 19, 19]
    for name, seq in (
        ("development", range(120, 125)),
        ("confirmation", range(125, 132)),
    ):
        root = tmp_path / name
        data = json.loads((root / "summary.json").read_text())
        assert data["testing"] == [
            [i, j, [0.92, 0.9551535, 0.98][(i - 120) % 3]] for i in seq for j in (-1, 1)
        ]
        assert set(map(int, data["folds"])) == set(seq)
        assert data["aggregate"]["test"]["fields"] == 2 * len(seq)
        assert data["aggregate"]["test"]["mean_mae"] == pytest.approx(
            0.0, abs=1e-15, rel=0
        )
        assert data["topology"]["test"]["totals"]["matched_1"] == 2 * len(seq)
        assert data["full_release_passed"] is False
        assert all(
            (root / f"{stem}.txt").exists()
            for stem in ("overview", "by_slope", "topology")
        )
    with pytest.raises(ValueError, match="empty"):
        control.run(tmp_path)


def test_balanced_external_panel() -> None:
    """Keep complete IC pairs together and cycle over three yields."""
    keys = control._external(140, 12)
    assert {i for i, j, e in keys} == set(range(140, 152))
    for arm in (-1, 1):
        for energy in (0.92, 0.9551535, 0.98):
            assert sum((j, e) == (arm, energy) for _, j, e in keys) == 4
    for args in [(120, 12), (140, 0), (140, 5)]:
        with pytest.raises(ValueError, match="fresh ICs"):
            control._external(*args)


def test_cropped_energy_and_split(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Crop the same density field in each arm, then restore the requested yield."""

    def reference(s, c, **options):
        assert options["box_len"] == 32.0
        return {"xhi_stages": [np.zeros_like(s)]}

    monkeypatch.setattr(control.synthetic.trajectory, "sparse_trajectory", reference)
    monkeypatch.setattr(control.model, "prepare", lambda s, c: {})
    rows = [control._case((218, j, 0.92), dimension=16) for j in (-1, 1)]
    np.testing.assert_array_equal(rows[0][1][1], rows[1][1][1])
    for _, (s, c, *_) in rows:
        assert c.shape == (16,) * 3
        assert c.mean() == pytest.approx(1.0)
        assert s.sum() / c.sum() == pytest.approx(0.92)
    keys = [(218, -1, 0.92), (218, 1, 0.92)]
    with pytest.raises(ValueError, match="overlap"):
        control._panel(tmp_path, {}, keys[:1], keys, rows)
    with pytest.raises(ValueError, match="Unpaired"):
        control._panel(tmp_path, {}, [], keys[::-1], rows)
