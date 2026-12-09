"""Verify inputs of the next cubed-sphere angular refinement."""

from pathlib import Path

import numpy as np
import pytest

from . import angular_check, island_refine_worker


def test_refinement_keeps_all_nonangular_controls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Pass each original seed and slope to a folded 8L, 32-dose transport."""
    assert set(island_refine_worker.CASES.values()) == set(angular_check.CASES.values())
    assert island_refine_worker.CASES[island_refine_worker.FOCUS_CASE] == (
        107097,
        6.5,
        "rising",
    )
    calls = []
    monkeypatch.setattr(
        island_refine_worker.teacher,
        "_run_settings",
        lambda *args, **kwargs: calls.append((args, kwargs)),
    )
    for name, case in island_refine_worker.CASES.items():
        island_refine_worker.run_case(tmp_path, tmp_path / "matched", name, 32)
        assert calls[-1] == (
            (
                tmp_path,
                tmp_path / "matched",
                name,
                32,
                *case,
                "path8_d1536",
                (8, 1536, 32),
            ),
            {"folded": True},
        )


def test_native_finer_transport_closes_and_resumes(tmp_path: Path) -> None:
    """Run the actual folded characteristic kernel, then reopen its final dose."""
    capacity = np.ones((2, 2, 2))
    source = np.zeros_like(capacity)
    source[0, 0, 0] = 6.8
    args = (source, capacity, 6.5, 4.0, (8, 1536, 32), 2, tmp_path, {"case": "tiny"})
    first, audit = island_refine_worker.teacher._solve_doses(*args, folded=True)
    second, resumed = island_refine_worker.teacher._solve_doses(*args, folded=True)
    assert 0 < audit["xHI_volume"] < 1
    assert 0 < audit["boundary_per_H"] < audit["emitted_per_H"]
    assert audit["relative_photon_residual"] < 2e-10
    np.testing.assert_array_equal(first, second)
    assert audit == resumed
