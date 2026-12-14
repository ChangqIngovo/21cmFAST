"""Checks for the independent synthetic PBS tasks and reference controls."""

import json
from pathlib import Path

import numpy as np
import pytest

from . import island_validation_panel as panel


def test_matrix_and_pairing(tmp_path: Path) -> None:
    """Lock disjoint ICs, common density, equal yield and distinct source arms."""
    tasks = panel.tasks()
    assert len(tasks) == len(set(tasks)) == 12
    assert len({settings[2] for settings in panel._CASES.values()}) == 12
    for group in ("native_16", "native_32", "sparse_32", "sparse_64"):
        assert {panel._CASES[t][3] for t in tasks if t.startswith(group + "_")} == {
            0.92,
            0.9551535,
            0.98,
        }
    for n in (16, 32, 64):
        s, c = panel._source(n, 7700, -1, 0.92)
        r, d = panel._source(n, 7700, 1, 0.92)
        np.testing.assert_array_equal(c, d)
        assert s.shape == r.shape == c.shape == (n,) * 3
        assert c.mean() == pytest.approx(1.0, rel=1e-14)
        assert not np.array_equal(s, r)
        for source in (s, r):
            assert source.sum() / c.sum() == pytest.approx(0.92, rel=1e-14)
    with pytest.raises(ValueError, match="case"):
        panel.run("../not_in_plan", tmp_path, 1)
    with pytest.raises(ValueError, match="threads"):
        panel.run(tasks[0], tmp_path, 0)
    assert not list(tmp_path.iterdir())


def test_worker_deadline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Defer both forecasts and labels when the worker's time has run out."""
    monkeypatch.setenv("PC_VALIDATION_STOP", "1")
    s, c = panel._source(8, 7704, -1, 0.92)
    with pytest.raises(TimeoutError, match="paused"):
        panel._forecast(s, c)
    with pytest.raises(TimeoutError, match="paused"):
        panel._reference("sparse", s, c, tmp_path, 1)
    assert not list(tmp_path.iterdir())


def test_source_only_predictions_and_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """No teacher field can enter either call to the shared frozen predictor."""
    calls = []
    monkeypatch.setitem(panel._CASES, "tiny", ("native", 16, 7701, 0.92))

    def forecast(s: np.ndarray, c: np.ndarray) -> dict:
        calls.append("source")
        return {
            "control": (
                np.full_like(c, 0.08),
                {"seconds": 1.25, "reserve": 0.0, "onset_stopped": True},
            )
        }

    def reference(
        method: str,
        s: np.ndarray,
        c: np.ndarray,
        directory: Path,
        threads: int,
        *,
        periods: int = 8,
        directions: int = 384,
        doses: int = 32,
    ) -> tuple:
        calls.append((method, periods, directions, doses))
        return np.full_like(c, 0.08), {"unabsorbed_per_H": 0.0, "seconds": 3.25}

    monkeypatch.setattr(panel, "_forecast", forecast)
    monkeypatch.setattr(panel, "_robustness", lambda *_: {})
    monkeypatch.setattr(panel, "_reference", reference)
    row = panel.run("tiny", tmp_path, 1)
    json.dumps(row, allow_nan=False)
    assert calls[:2] == ["source", "source"]
    assert (
        calls[2:7]
        == calls[7:]
        == [
            ("native", 8, 96, 32),
            ("native", 8, 384, 32),
            ("native", 4, 384, 32),
            ("native", 8, 384, 64),
            ("sparse", 8, 384, 32),
        ]
    )
    assert row["group"] == "native_16"
    assert list(row["models"]) == ["control"]
    result = row["models"]["control"]
    assert result["response"]["pair_pass"]
    for arm in ("falling", "rising"):
        assert result["fields"][arm]["seconds"] == 1.25
        assert result["fields"][arm]["mae"] == 0.0
        assert not result["fields"][arm]["reference_reserve_inferred"]
        assert len(row["metadata"]["references"][arm]["controls"]) == 4


@pytest.mark.parametrize("method", ["sparse", "native"])
def test_reference_resume_and_mismatch(tmp_path: Path, method: str) -> None:
    """Both CPU solvers must resume identical inputs and reject a stale source."""
    s, c = panel._source(4, 7702, -1, 0.92)
    x, info = panel._reference(method, s, c, tmp_path, 1, directions=96, doses=2)
    assert info["relative_photon_residual"] <= 2e-10
    assert info["unabsorbed_per_H"] + np.average(1 - x, weights=c) == pytest.approx(
        0.92, abs=2e-10
    )
    y, resumed = panel._reference(method, s, c, tmp_path, 1, directions=96, doses=2)
    assert resumed["resumed"]
    np.testing.assert_array_equal(x, y)
    with pytest.raises(ValueError, match="checkpoint"):
        panel._reference(method, s * 0.9, c, tmp_path, 1, directions=96, doses=2)


def test_response_and_periodic_symmetry(monkeypatch: pytest.MonkeyPatch) -> None:
    """Distinguish a local inversion from a shifted prediction."""
    s, c = panel._source(8, 7705, -1, 0.92)

    def simple(s: np.ndarray, c: np.ndarray) -> dict:
        return {
            "cell": (np.exp(-s / c), {"relative_photon_residual": 0.0}),
            "reverse": (1 - np.exp(-s / c), {"relative_photon_residual": 0.0}),
        }

    monkeypatch.setattr(panel, "_forecast", simple)
    result = panel._robustness(s, c, simple(s, c))
    assert result["cell"]["monotone"]
    assert result["cell"]["contracting"]
    assert result["cell"]["shift_max_abs"] == 0.0
    assert result["cell"]["axis_mask_changes"] == 0
    assert not result["reverse"]["monotone"]
