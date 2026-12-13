"""Test paired native pilots with lightweight synthetic teacher replacements."""

import hashlib
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pytest

from . import island_priority_native as pilot


def test_crop_panel() -> None:
    """Keep paired densities identical and renormalize the cropped yields."""
    for ic, n, yield_per_h in ((160, 16, 0.9551535), (161, 8, 0.92), (162, 8, 0.98)):
        s, c = pilot._source(ic, -1, n, yield_per_h)
        t, d = pilot._source(ic, 1, n, yield_per_h)
        assert s.shape == t.shape == c.shape == (n,) * 3
        assert not np.array_equal(s, t)
        np.testing.assert_array_equal(c, d)
        assert c.mean() == pytest.approx(1.0, abs=1e-14, rel=0)
        for a in (s, t):
            assert a.sum() / c.sum() == pytest.approx(yield_per_h, abs=1e-14, rel=0)
        _, full = pilot.synthetic._source(ic, -1, yield_per_h)
        cut = slice(16 - n // 2, 16 + n // 2)
        part = full[cut, cut, cut]
        np.testing.assert_array_equal(c, part / part.mean())


def test_paired_pilot(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Measure absolute island errors without inferring angular stability."""
    path = tmp_path / "control_model.json"
    work = tmp_path / "results"
    head = {"schema": pilot.model.SCHEMA}
    path.write_text(json.dumps(head))
    calls = []

    def result(s: np.ndarray, c: np.ndarray, is_sparse: bool) -> dict:
        x = np.full_like(c, 0.13)
        x[4 if is_sparse else 0, 0, 0] = 0.95
        reserve = float(np.mean(s - c * (1 - x)))
        return {"xhi_stages": [None, x], "unabsorbed_per_H": [0.0, reserve]}

    def native(
        s: np.ndarray, c: np.ndarray, *, work: Path, threads: int, **kw: object
    ) -> dict:
        assert kw == {
            "directions": 384,
            "redshift": 6.5,
            "box_len": 2.0 * len(c),
            "periods": 8,
        }
        assert threads == 1
        calls.append(work)
        return result(s, c, False)

    def sparse(s: np.ndarray, c: np.ndarray, **kw: object) -> dict:
        assert kw == {
            "directions": 384,
            "redshift": 6.5,
            "box_len": 2.0 * len(c),
            "periods": 8,
            "stages": (0, 32),
        }
        return result(s, c, True)

    def predict(weights: dict, state: tuple) -> dict:
        assert weights == head
        row = result(*state, False)
        return {
            "test": (row["xhi_stages"][-1], {"reserve": row["unabsorbed_per_H"][-1]})
        }

    monkeypatch.setattr(pilot, "ProcessPoolExecutor", ThreadPoolExecutor)
    monkeypatch.setattr(pilot.trajectory, "native_trajectory", native)
    monkeypatch.setattr(pilot.trajectory, "sparse_trajectory", sparse)
    monkeypatch.setattr(pilot.model, "prepare", lambda s, c: (s, c))
    monkeypatch.setattr(pilot.model, "predict_all", predict)
    monkeypatch.setattr(pilot.model, "MODES", ("test",))
    pilot.run(path, work, workers=2)
    assert len(set(calls)) == len(calls) == 6
    assert all(p.parent == work for p in calls)
    report = json.loads((work / "summary.json").read_text())
    assert report["complete"]
    assert not report["full_release_passed"]
    assert report["model_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert report["model_schema"] == pilot.model.SCHEMA
    assert len(report["fields"]) == 6
    assert len((work / "overview.txt").read_text().splitlines()) == 3
    fixed, shifted = (report["aggregate"][k] for k in ("test", "sparse384"))
    assert fixed["cells"] == 10240
    assert "6/6" in (work / "overview.txt").read_text().splitlines()[-1]
    assert fixed["matched_iou_gt_half"] == 6
    assert shifted["matched_iou_gt_half"] == 0
    assert fixed["mean_mae"] == fixed["grid_errors"] == 0
    assert fixed["gate_passes"]["power"] == 6
    assert "objects" not in fixed["gate_passes"]
    assert shifted["grid_errors"] == 12
    assert shifted["missed_islands"] == shifted["false_islands"] == 6
    assert shifted["voxel_mae"] == pytest.approx(
        (0.95 - 0.13) * 12 / 10240, abs=1e-14, rel=0
    )
    with pytest.raises(ValueError, match="empty"):
        pilot.run(path, work)
    with pytest.raises(ValueError, match="workers"):
        pilot.run(path, tmp_path / "bad", workers=0)
    path.write_text('{"schema":"wrong"}')
    with pytest.raises(ValueError, match="schema"):
        pilot.run(path, tmp_path / "bad")
    assert len(calls) == 6
