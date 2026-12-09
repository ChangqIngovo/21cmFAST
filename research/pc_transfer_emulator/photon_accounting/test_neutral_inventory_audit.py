"""Validate dose-wise neutral accounting independently of pinned emulator labels."""

from decimal import Decimal, localcontext

import numpy as np
import pytest

from research.pc_matched.rt import MPC_CM

from . import neutral_inventory_audit as audit


def _reference(source, capacity, box, directions, periods, doses, **stopping):
    return audit.solver.solve(
        source,
        capacity,
        box_len=box,
        redshift=5.0,
        nH_mean_comoving_cm3=audit.CAMPAIGN_NH,
        sigma_cm2=audit.CAMPAIGN_SIGMA,
        directions=directions,
        exposure_steps=doses,
        boundary="source_periodic_cube",
        source_cube_periods=periods,
        **stopping,
    )


def test_partial_nonuniform_field_and_inventory():
    """The ordinary, spatially varying solution agrees with the original folded solver."""
    rng = np.random.default_rng(137)
    c = rng.uniform(0.5, 1.5, (4,) * 3)
    s = 0.85 * rng.poisson(1, c.shape)
    raw = _reference(s, c, 1.0, 24, 2, 8)
    h, measured = audit.rebased(
        s, c, z=5.0, box=1.0, directions=24, periods=2, doses=8, threads=1
    )
    np.testing.assert_allclose(h / c, 1 - raw["ionized"] / c, atol=3e-15, rtol=0)
    assert 0.05 < np.mean(h / c) < 0.95
    assert measured["escape_per_H"] == pytest.approx(
        raw["audit"]["escaped_photons"] / c.sum(), abs=2e-15
    )
    assert measured["pending_per_H"] == pytest.approx(
        raw["audit"]["remaining_photons"] / c.sum(), abs=2e-15
    )
    assert abs(measured["spatial_ledger_residual_per_H"]) < 3e-15


def test_uniform_six_ray_decimal_solution_below_one_ulp():
    """Check against an 80-decimal calculation through an axial half- and full chord."""
    c = np.ones((3,) * 3)
    s = 4 * c
    box, doses = 0.5, 32
    with localcontext() as ctx:
        ctx.prec = 80
        h = Decimal(1)
        coefficient = Decimal.from_float(
            audit.CAMPAIGN_SIGMA * audit.CAMPAIGN_NH * 36 * (box / 3 * MPC_CM)
        )
        for _ in range(doses):
            photons = Decimal(4) / doses
            for k in (coefficient / 2, coefficient):
                fraction = (1 - (-k * h).exp()) * (1 - (-k * photons).exp())
                absorbed = -(1 - fraction).ln() / k
                h -= absorbed
                photons -= absorbed
    raw = _reference(s, c, box, 6, 1, doses)
    remaining, measured = audit.rebased(
        s, c, z=5.0, box=box, directions=6, periods=1, doses=doses, threads=1
    )
    np.testing.assert_allclose(remaining, float(h), atol=0, rtol=4e-13)
    assert 0 < float(h) < np.spacing(1.0) / 100
    assert np.max(np.abs((1 - raw["ionized"]) - float(h))) > 0.5 * float(h)
    assert measured["escape_per_H"] == pytest.approx(3 + float(h), abs=5e-15, rel=0)
    assert measured["pending_per_H"] == 0


def test_fully_transparent_continuation_releases_source():
    """With zero atoms globally, photons continue to the finite boundary."""
    c = np.zeros((3,) * 3)
    s = np.ones_like(c)
    raw = _reference(s, c, 1.0, 6, 1, 1, absolute_tail_photons=1e-7)
    assert raw["audit"]["remaining_neutral"] == 0
    assert raw["audit"]["remaining_photons"] == 0
    assert raw["audit"]["escaped_photons"] == pytest.approx(s.sum())


def test_rebased_checkpoints_resume_and_pin_source(tmp_path, monkeypatch):
    """Resume without repeating an accepted dose or transferring radiation into the next dose."""
    c = np.ones((3,) * 3)
    s = 2 * c
    args = {
        "box": 0.5,
        "z": 5.0,
        "directions": 6,
        "periods": 1,
        "doses": 4,
        "threads": 1,
    }
    expected_h, expected_ledger = audit.rebased(s, c, **args)
    original = audit.solver.solve
    calls = 0

    def stop_after_two(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 3:
            raise RuntimeError("simulated worker stop")
        return original(*args, **kwargs)

    monkeypatch.setattr(audit.solver, "solve", stop_after_two)
    checkpoint = tmp_path / "remaining.npz"
    with pytest.raises(RuntimeError, match="simulated worker stop"):
        audit.rebased(s, c, checkpoint=checkpoint, **args)
    monkeypatch.setattr(audit.solver, "solve", original)
    with pytest.raises(ValueError, match="Changed neutral-inventory checkpoint"):
        audit.rebased(1.01 * s, c, checkpoint=checkpoint, **args)
    remaining, ledger = audit.rebased(s, c, checkpoint=checkpoint, **args)
    np.testing.assert_array_equal(remaining, expected_h)
    assert expected_ledger == ledger


def test_only_signed_near_zero_endpoint_or_power_failures_trigger(tmp_path):
    """Other scientific failures cannot qualify the raw coeval for a numerical rebase."""
    from . import neutral_inventory_gadi as gadi

    eps = np.finfo(float).eps
    scores = {
        "prediction_max_xhi": 0.0,
        "reference_max_xhi": 2 * eps,
        "gates": {"power": False, "endpoint": False},
    }
    assert gadi._eligible(scores)
    assert not gadi._eligible({**scores, "reference_max_xhi": 0.01})
    assert not gadi._eligible({**scores, "gates": {"power": True, "endpoint": True}})
    row = {
        "seed": 113,
        "z": 3.0,
        "slope": "rising",
        "selection_sha256": "selected",
        "score": scores,
    }
    target = tmp_path / "score_seed113_z3.json"
    raw = {"seed": 113, "z": 3.0, "scope": "score", "arms": {"rising": row}}
    gadi.write(target, gadi.data.signed(raw))
    assert [
        (seed, z, arm) for (seed, z, arm), _ in gadi._candidates(tmp_path, "selected")
    ] == [(113, 3.0, "rising")]
    with pytest.raises(ValueError, match="Changed identity"):
        list(gadi._candidates(tmp_path, "changed"))
    gadi.write(target, {**gadi.data.signed(raw), "seed": 114})
    with pytest.raises(ValueError, match="Changed V3"):
        list(gadi._candidates(tmp_path, "selected"))


def test_gadi_audit_keeps_original_and_requires_independent_ledger(
    tmp_path, monkeypatch
):
    """A new reference may supersede a numerical comparison only after its own budget closes."""
    from . import neutral_inventory_gadi as gadi

    c = np.ones((8,) * 3)
    s = 1.5 * c
    forecast = np.zeros_like(c)
    raw = np.zeros_like(c)
    raw[0, 0, 0] = 2 * np.finfo(float).eps
    incoming = 0.5 * c.size
    native_audit = {"predicted_unabsorbed": incoming, "relative_photon_residual": 0.0}
    original = gadi.study.assess(
        forecast, raw, forecast, s, c, 3.0, 256.0, native_audit, incoming
    )
    identity = {
        "seed": 22,
        "z": 3.0,
        "slope": "rising",
        "native_sha256": "source",
        "ic_sha256": "ic",
        "selection_sha256": "selection",
    }
    signed = {"arms": {"rising": {**identity, "score": original}}}
    monkeypatch.setattr(
        gadi.scorer,
        "_forecast",
        lambda *args: ({"s": s, "c": c}, forecast, native_audit, identity),
    )
    monkeypatch.setattr(
        gadi.data,
        "reference",
        lambda study, work, seed, z, arm, q, *args: (
            raw if q == 1536 else forecast,
            incoming,
        ),
    )
    monkeypatch.setattr(gadi, "_reference_flux", lambda *args: (incoming, 0.0))
    assert gadi._eligible(original)
    for i, residue in enumerate((0.0, 0.01)):
        run_dir = tmp_path / str(i)
        run_dir.mkdir()
        measured = {
            "escape_per_H": 0.5,
            "pending_per_H": 0.0,
            "increment_ledger_residual_per_H": residue,
            "spatial_ledger_residual_per_H": 0.0,
        }
        monkeypatch.setattr(
            gadi.audit,
            "rebased",
            lambda *args, values=measured, **kwargs: (forecast.copy(), values),
        )
        gadi._run(tmp_path, tmp_path, (22, 3.0, "rising"), run_dir, signed, 1)
        result = gadi.data.read_result(run_dir / "result.json")
        assert result["raw_model_comparison"]["gates"]["endpoint"] is False
        assert result["rebased_model_comparison"]["gates"]["endpoint"]
        assert result["endpoint_and_power_resolved"] == (i == 0)
