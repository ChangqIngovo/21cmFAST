"""Pilot loader tests with real input and output codecs and a mock RT solver."""

import json

import numpy as np
import pytest

from research.pc_transfer_emulator.photon_accounting import c2ray_es_rt as rt
from research.pc_transfer_emulator.photon_accounting import c2ray_matched as matched
from research.pc_transfer_emulator.photon_accounting import c2ray_original as control
from research.pc_transfer_emulator.photon_accounting.test_c2ray_original import (
    archives as archives,  # noqa: PLC0414 - register shared pytest fixture
)
from research.pc_transfer_emulator.photon_accounting.test_c2ray_original import (
    simulation as simulation,  # noqa: PLC0414 - register shared pytest fixture
)


@pytest.fixture
def pilot(simulation, tmp_path):
    root, calls, _ = simulation
    result = tmp_path / "pilot"
    matched.run(
        matched=root, upstream=tmp_path, output=result, reference_z=control.REFERENCE_Z
    )
    assert len(calls) == 2
    return result


@pytest.mark.parametrize("archives", [control.panel.EPOCHS], indirect=True)
def test_load_endpoint_axes_and_native_units(pilot):
    data = rt.load_rt(pilot)
    for i, arm in enumerate(("falling", "rising")):
        state = data[arm]
        np.testing.assert_array_equal(state["z"], control.panel.EPOCHS)
        # Pilot holds the gas contrast at z=8 while proper density dilutes.
        assert (state["redshift_mid"] > state["z"]).all()
        assert state["xHI"].shape == state["capacity"].shape == (48, 16, 16, 16)
        assert np.all(state["xHI"][:, 3, 4, 5] == 0.99)
        assert state["xHI"][-1, 0, 0, 0] == pytest.approx(0.4 - (3 + i) / 50)
        assert (state["temperature_K"] == 100).all()
        assert (state["native_totrec"] == 0).all()
        assert (state["native_recomions"] == 0).all()
        assert (state["dt_seconds"] > 0).all()
        assert np.all(np.diff(state["density_mid_cm3"][:, 0, 0, 0]) < 0)
        np.testing.assert_array_equal(state["capacity"][0], state["capacity"][-1])
        assert state["metadata"]["clumping_factor"] == 1
        assert state["metadata"]["ledger_passed"] is True


def test_preserve_failed_ledger_for_diagnostic_analysis(pilot):
    path = pilot / "falling/transport.json"
    transport = json.loads(path.read_text())
    transport["steps"][0]["primary_absorptions"] *= 0.9
    path.write_text(json.dumps(transport))
    with pytest.raises(ValueError, match="ledger"):
        rt.load_rt(pilot)
    ledger = matched._ledger(transport)
    for file in (pilot / "falling/summary.json", pilot / "summary.json"):
        payload = json.loads(file.read_text())
        if "arms" in payload:
            payload["arms"]["falling"]["ledger"] = ledger
            payload["ledger_passed"] = False
        else:
            payload["ledger"] = ledger
        file.write_text(json.dumps(payload))
    data = rt.load_rt(pilot)
    assert data["falling"]["metadata"]["ledger_passed"] is False
    assert data["rising"]["metadata"]["ledger_passed"] is True


def test_reject_changed_source_identity(pilot):
    path = pilot / "pair.json"
    pair = json.loads(path.read_text())
    pair["inputs"][0]["falling"]["arrays"]["s"] = "different"
    path.write_text(json.dumps(pair))
    with pytest.raises(ValueError, match="source history"):
        rt.load_rt(pilot)


def test_reject_changed_native_binary(pilot):
    with (pilot / "falling/native_output.bin").open("ab") as stream:
        stream.write(b"changed")
    with pytest.raises(ValueError, match="digest"):
        rt.load_rt(pilot)
