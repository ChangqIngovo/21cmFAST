"""Checks for serial, coeval-aware, frozen forecasts without label access."""

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

from research.pc_analytic_emulator.late_candidate import local_bound

from . import island_validation_infer as infer
from .test_island_ordered_model import _inputs


@pytest.mark.parametrize("energy", [0.0, 1.0e-4, 0.0001312, 1.0e-3, 2.0])
def test_high_z_near_fully_neutral_projection(energy: float) -> None:
    """A near-cap mass projection must stay bracketed for all frozen modes."""
    c = np.ones((8,) * 3)
    s = energy * c
    pred = infer.predict_all(s, c, redshift=20.0, box_len=16.0)
    for x, audit in pred.values():
        assert np.isfinite(x).all()
        assert np.all((x >= 0.0) & (x <= 1.0))
        assert audit["relative_photon_residual"] < 1.0e-9
        json.dumps(audit, allow_nan=False)


def test_frozen_models_and_shared_graphs(monkeypatch):
    """Match the original calibration routines, including the v4 projection."""
    s, c = _inputs(925)
    s += 0.01 * c  # Fill the weak-donor family of the mixed graph.
    frozen = infer._weights(infer.BRIDGE)
    direct = infer._weights(infer.DIRECT)
    archived = Path(__file__).with_name("carry_32_z65_v1.json").read_bytes()
    assert hashlib.sha256(archived).hexdigest() == direct["carry_sha256"]
    assert json.loads(archived) == frozen["carry"]
    assert direct["training_ics"] == (
        frozen["carry"]["small_ics"] + frozen["carry"]["added_ics"]
    )
    reference = infer.bridge.predict_all(frozen, infer.bridge.prepare(s, c))
    for mode in ("carry030Expanded", "eventAllBlend"):
        reference[mode] = infer.carry.predict(frozen["carry"], s, c, mode=mode)
    reference["directExpanded"] = infer.direct.predict(direct, s, c)
    calls = []
    original = infer.event.encode

    def counted(*args, **kwargs):
        calls.append((kwargs.get("carry", False), kwargs.get("weak_limit")))
        return original(*args, **kwargs)

    monkeypatch.setattr(infer.event, "encode", counted)
    pred = infer.predict_all(s, c, redshift=6.5, box_len=16)
    assert tuple(pred) == infer.MODES
    assert calls == [(True, None), (True, 0.03), (False, None)]
    assert pred["carry030"][1]["activation"]["donors_96"] > 0
    assert pred["carryAll"][1]["residual_source"] == "raw"
    assert pred["carry030"][1]["residual_source"] == "raw"
    for mode, (x, audit) in pred.items():
        y, old = reference[mode]
        np.testing.assert_array_equal(x, y)
        assert all(audit[k] == value for k, value in old.items())
        json.dumps(audit, allow_nan=False)
        timing = audit["timing"]
        assert 0 < audit["seconds"] <= timing["all_modes_seconds"]
        assert audit["seconds"] == pytest.approx(
            timing["context_seconds"]
            + timing["graph_seconds"]
            + timing["decode_seconds"]
        )
        assert audit["relative_photon_residual"] < 1e-12
        assert audit["onset_applicable"] == (mode != "directExpanded")
    assert not pred["directExpanded"][1]["onset_stopped"]


def test_opacity_transfer_and_cached_geometry():
    """Hold opacity fixed across two geometries and recheck the unscaled cache."""
    s, c = _inputs(926)
    # Keep enough neutral mass for the absorption bound to be active.
    s *= 0.8
    s[0, 0, 0] = c[0, 0, 0]
    old = infer.event.encode(s, c, carry=True, min_fraction=0.0)
    modes = ("balanced_carryAllExpanded", "carry030", "directExpanded")
    # Halve (1+z), then compensate with four times the comoving cell width.
    a = infer.predict_all(s, c, redshift=6.5, box_len=4, modes=modes)
    b = infer.predict_all(s, c, redshift=2.75, box_len=16, modes=modes)
    original = infer.predict_all(s, c, redshift=6.5, box_len=16, modes=modes)
    upper = local_bound(s, c, 6.5, 4)
    for mode in modes:
        x, audit = a[mode]
        np.testing.assert_array_equal(x, b[mode][0])
        assert (x <= upper + 1e-14).all()
        assert audit["transfer"]
        assert audit["cell_size_cMpc"] == 0.5
        assert np.max(abs(x - original[mode][0])) > 1e-7
    current = infer.event.encode(s, c, carry=True, min_fraction=0.0)
    np.testing.assert_array_equal(old[0], current[0])
    assert old[1] == current[1]


@pytest.mark.parametrize("factor", [0.0, 0.5, 1.08, 2.0])
def test_endpoints_and_transfer(factor):
    """Check zero photons, partial absorption, near saturation and excess."""
    s, c = _inputs(700)
    photons = factor * (c if factor in (0.0, 2.0) else s)
    upper = local_bound(photons, c, 6.4, 16)
    for x, audit in infer.predict_all(photons, c, redshift=6.4, box_len=16).values():
        assert np.all((x >= 0) & (x <= upper + 1e-14))
        assert audit["relative_photon_residual"] < 1e-12
        assert np.sum(photons - (1 - x) * c) / c.sum() == pytest.approx(
            audit["reserve"], abs=1e-12
        )
        if factor == 0:
            np.testing.assert_array_equal(x, 1)
        if factor == 2:
            assert audit["reserve"] == pytest.approx(1)


def test_direct_only_skips_all_compilation(monkeypatch):
    """Direct-only inference is independent of the graph libraries."""

    def forbidden(*args, **kwargs):
        pytest.fail("A neural-only forecast attempted graph compilation")

    monkeypatch.setattr(infer.ordered, "_compile", forbidden)
    monkeypatch.setattr(infer.event, "_compile", forbidden)
    result = infer.predict_all(
        *_inputs(927), redshift=6.4, box_len=16, modes=("directExpanded",)
    )
    assert result["directExpanded"][1]["graph"] is None


def test_preflight_limits_and_integrity(monkeypatch):
    """Budget for dense L256 and reject invalid runs before graph allocation."""
    plan = infer.memory_plan(128)
    assert plan["event_pool_bytes"] > 13 * 2**30
    assert plan["ordered_pool_bytes"] > 13 * 2**30
    assert 16 * 1024 < plan["required_mib"] <= 24 * 1024
    assert infer.memory_plan(128, ("directExpanded",))["event_pool_bytes"] == 0
    s, c = _inputs(928)
    with pytest.raises(MemoryError, match="below estimate"):
        infer.predict_all(s, c, redshift=6.5, box_len=16, memory_mib=1)
    with pytest.raises(ValueError, match="redshift"):
        infer.predict_all(s, c, redshift=-1, box_len=16)
    with pytest.raises(ValueError, match="box"):
        infer.event.encode(s, c, box_len=np.nan)
    with pytest.raises(ValueError, match="unique"):
        infer.predict_all(s, c, redshift=6.5, box_len=16, modes=("carry",))
    monkeypatch.setitem(infer.SHA256, infer.BRIDGE, "tampered")
    with pytest.raises(ValueError, match="Frozen weights changed"):
        infer.predict_all(s, c, redshift=6.5, box_len=16)
