"""Verify dose restart, exact tiled geometry and independent paired measurements."""

import json
from pathlib import Path

import numpy as np
import pytest

from . import final_teacher_check as run


@pytest.mark.parametrize(
    ("periods", "directions", "doses"),
    [(1, 96, 32), (2, 96, 4), (1, 384, 4), (1, 96, 64)],
)
def test_doses_match_monolithic(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    periods: int,
    directions: int,
    doses: int,
) -> None:
    """Compare a restarted exposure and all its inventories to the monolithic solver."""
    rng = np.random.default_rng(128)
    s = np.zeros((4, 4, 4))
    s[1, 1, 2] = 67.0
    c = rng.uniform(0.2, 1.8, s.shape)
    ref = run.solver.solve(
        np.tile(s, (periods,) * 3),
        np.tile(c, (periods,) * 3),
        box_len=256.0 * periods,
        redshift=6.4,
        nH_mean_comoving_cm3=run.CAMPAIGN_NH,
        sigma_cm2=run.CAMPAIGN_SIGMA,
        boundary="source_periodic_cube",
        directions=directions,
        exposure_steps=doses,
        threads=1,
        max_sweeps=1000000,
    )
    solver = run.solver.solve
    calls = 0

    def interrupt(*args: object, **kwargs: object) -> dict:
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("interrupted")
        return solver(*args, **kwargs)

    monkeypatch.setattr(run.solver, "solve", interrupt)
    cfg = (s, c, 6.4, 256.0, (periods, directions, doses), 1, tmp_path, {"id": 42})
    with pytest.raises(RuntimeError, match="interrupted"):
        run._solve_doses(*cfg)
    with np.load(tmp_path / "checkpoint.npz") as state:
        assert json.loads(str(state["state"]))["completed"] == 2
    monkeypatch.setattr(run.solver, "solve", solver)
    with pytest.raises(ValueError, match="stale dose checkpoint"):
        run._solve_doses(*cfg[:-1], {"id": 43})
    field, result = run._solve_doses(*cfg)
    np.testing.assert_allclose(
        field, 1.0 - ref["ionized"][:4, :4, :4] / c, atol=1.0e-13, rtol=0.0
    )
    assert result["relative_photon_residual"] < 2.0e-12
    assert result["boundary_per_H"] == pytest.approx(
        ref["audit"]["escaped_photons"] / ref["audit"]["atom_total"], abs=1.0e-13
    )
    assert result["pending_per_H"] == pytest.approx(
        ref["audit"]["remaining_photons"] / ref["audit"]["atom_total"], abs=1.0e-13
    )


@pytest.mark.parametrize("folded", [True, False])
def test_saturation_restart_matches_full_folded_solver(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, folded: bool
) -> None:
    """Cross the starting inventory budget and resume the next, fully ionized dose."""
    c = np.ones((4,) * 3)
    s = 3 * c
    periods, directions, doses = 2, 24, 8
    solver = run.solver.solve
    reference = solver(
        s,
        c,
        box_len=2.0,
        redshift=5.0,
        nH_mean_comoving_cm3=run.CAMPAIGN_NH,
        sigma_cm2=run.CAMPAIGN_SIGMA,
        boundary="source_periodic_cube",
        source_cube_periods=periods,
        directions=directions,
        exposure_steps=doses,
    )
    cfg = (s, c, 5.0, 2.0, (periods, directions, doses), 1, tmp_path, {"seed": 1})
    threshold = run.TOLERANCE * c.sum() / doses
    calls = []

    def interrupt(*args, **kwargs):
        if len(calls) == 4:
            raise RuntimeError("interrupt after first saturated dose")
        audit = solver(*args, **kwargs)
        calls.append(audit["audit"])
        return audit

    monkeypatch.setattr(run.solver, "solve", interrupt)
    with pytest.raises(RuntimeError, match="interrupt after first saturated dose"):
        run._solve_doses(*cfg, folded=folded)
    copies = 1 if folded else periods**3
    assert 0 < calls[2]["remaining_neutral"] < threshold * copies
    assert calls[3]["absolute_tail_photons"] == threshold * copies
    assert calls[3]["remaining_neutral"] == 0
    with np.load(tmp_path / "checkpoint.npz") as checkpoint:
        assert json.loads(str(checkpoint["state"]))["completed"] == 4
    monkeypatch.setattr(run.solver, "solve", solver)
    xhi, result = run._solve_doses(*cfg, folded=folded)
    assert result["absolute_tail_kernel_sha256"] == calls[3]["kernel_source_sha256"]
    np.testing.assert_array_equal(xhi, 1 - reference["ionized"] / c)
    for field, budget in [
        ("boundary_per_H", "escaped_photons"),
        ("pending_per_H", "remaining_photons"),
    ]:
        assert result[field] == pytest.approx(
            reference["audit"][budget] / c.sum(), abs=1e-14, rel=0
        )
    assert result["relative_photon_residual"] < 1e-14


def test_absolute_tail_near_saturation_tracks_pending_and_escape() -> None:
    """When the bright ray exits first, the faint opposite ray remains in flight."""
    c = np.ones((4,) * 3)
    weak = 1e-10
    result = run.solver.solve(
        c,
        c,
        box_len=2.0,
        redshift=5.0,
        nH_mean_comoving_cm3=run.CAMPAIGN_NH,
        sigma_cm2=0.0,
        boundary="source_periodic_cube",
        source_cube_periods=2,
        directions=6,
        exposure_steps=1,
        initial_ionized=np.nextafter(c, 0),
        emission_weights=np.array([weak, 0.0, 0.0, 0.0, 0.0, 1 - weak]),
        absolute_tail_photons=1e-7,
    )
    audit = result["audit"]
    assert audit["remaining_neutral"] < audit["absolute_tail_photons"]
    assert audit["remaining_photons"] == pytest.approx(weak * c.sum(), rel=1e-14)
    assert audit["escaped_photons"] == pytest.approx((1 - weak) * c.sum(), abs=1e-14)
    assert audit["absorbed"] == 0
    assert audit["ledger_passed"]


def test_report_requires_all_fields_and_shared_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Detect oppositely signed slopes and neutral structure on a phase-shifted field."""
    seed, z = 107031, 6.5
    tests = {key: vals for key, vals in run.CASES.items() if vals[:2] == (seed, z)}
    monkeypatch.setattr(run, "CASES", tests)
    monkeypatch.setattr(run, "SEEDS", (seed,))
    monkeypatch.setattr(run, "EPOCHS", (z,))
    assert not run._report(tmp_path)["complete"]
    for key, (_, _, slope, variant) in tests.items():
        changed = slope == "rising" and variant == "directions"
        field = np.zeros((8,) * 3)
        field[0, 0 if changed else 1, 1] = 1.0
        x = 0.08 if slope == "rising" else 0.05
        if changed:
            x = 0.045
        core = np.packbits(field > 0.9)
        path = tmp_path / key / "result.json"
        who = {
            "case": key,
            "commit": tmp_path.name,
            "seed": seed,
            "z": z,
            "slope": slope,
            "variant": variant,
            "settings": list(run.SETTINGS[variant]),
            "arrays": {"c": "common", "s": slope},
            "ic_sha256": "ic",
            "target_archive_sha256": "target",
            "archive_sha256": slope,
            "kernel": "kernel",
        }
        row = {
            "identity": who,
            "xHI_mass": x,
            "xHI_volume": x,
            "strong_neutral_cells": 1,
            "core_sha256": run._digest(core),
            "spectra": run.spectra.spectra(field, np.ones_like(field)),
            "mean_B": float(field.mean()),
            "emitted_per_H": 1.0,
        }
        run.write(path, dict(row, checksum=run._checksum(row)))
        run.archive(path.with_name("core.npz"), core=core)
    result = run._report(tmp_path)
    assert result["complete"]
    assert not result["all_checks_passed"]
    comparison = result["comparisons"][0]
    assert comparison["volume_response_change_pp"]["directions"] == pytest.approx(-3.5)
    scores = comparison["changes_relative_to_production"]["directions"]["rising"]
    assert scores["core_fp"] == scores["core_fn"] == 1
    assert not scores["core_pass"]
    assert scores["strict_power_pass"]
    row = run._read(path)
    row["identity"]["arrays"]["c"] = "changed"
    run.write(path, dict(row, checksum=run._checksum(row)))
    with pytest.raises(ValueError, match="different density"):
        run._report(tmp_path)
