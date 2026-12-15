"""End-to-end comparison with synthetic stock fields and a binary RT stand-in."""

import csv
import json
import struct

import numpy as np
import pytest

from research.c2ray_teacher import build, runner

from . import c2ray_equal as equal
from . import c2ray_equal_es as es
from .test_c2ray_equal_es import _stub
from .test_c2ray_matched import _decode


def _launch(exe, path, dest, workers):
    """Exercise the actual Fortran input/output formats on an asymmetric grid."""
    assert workers == 32
    dest.mkdir()
    _, _, gas, steps = _decode(path)
    n = len(gas)
    binary = dest / "native_output.bin"
    counters = []
    elapsed = 0.0
    with binary.open("wb") as f:
        f.write(b"C2RTOUT1")
        f.write(
            struct.pack(
                "<4i", n, len(steps), len(build.FIELD_NAMES), len(build.META_NAMES)
            )
        )
        for i, ((dt, z, box), density, source) in enumerate(steps):
            elapsed += dt
            photons = source.sum() * dt
            meta = dict.fromkeys(build.META_NAMES, 0.0)
            meta.update(
                time_seconds=elapsed,
                dt_seconds=dt,
                redshift_mid=z,
                proper_box_cm=box,
                emitted_photons=photons,
            )
            np.asarray(list(meta.values()), dtype="<f8").tofile(f)
            fields = dict.fromkeys(build.FIELD_NAMES, np.zeros_like(gas))
            fields["density_total_cm3"] = density
            fields["temperature_K"] = np.full_like(gas, 1e4)
            fields["xHII"] = np.full_like(gas, (i + 1) / (len(steps) + 1))
            fields["xHII"][1, 2, 3] = 0.0
            for values in fields.values():
                f.write(values.astype("<f8").tobytes(order="F"))
            counters.append(
                {
                    "step": i + 1,
                    "nominal_emitted_photons": photons,
                    "transported_emitted_photons": photons * 1.05 / 0.99,
                    "primary_absorptions": photons * 1.05,
                    "boundary_outflow_photons": 0.0,
                    "lls_loss_photons": 0.0,
                    "photon_residual_over_nominal_emitted": 0.05,
                    "photon_residual_over_transported_emitted": -0.01,
                }
            )
    state = build.read_output(binary)
    state["transport_diagnostics"] = {
        "counter_integrity_passed": True,
        "steps": counters,
        "cumulative": counters[0],
    }
    timing = {
        "seconds": 1.0,
        "physical_controls": {
            "blackbody_temperature_K": 50000.0,
            "clumping_factor": 1.0,
        },
    }
    return state, timing


def test_full_equal_grid_pair(tmp_path, monkeypatch):
    _stub(monkeypatch)
    monkeypatch.setattr(runner, "_build", lambda *_: None)
    monkeypatch.setattr(runner, "_launch", _launch)
    stock, rt, output = (tmp_path / name for name in ("es", "rt", "results"))
    es.run(output=stock, workers=1)
    equal.simulate(es=stock, rt=rt, upstream=tmp_path)
    equal.report(es=stock, rt=rt, output=output, rays=64)
    result = json.loads((output / "summary.json").read_text())
    assert result["native_ES_dimension"] == result["native_RT_dimension"] == 24
    assert result["complete"] and not result["rt_ledger_passed"]
    assert result["ledger_tolerance"] == 1e-9
    assert result["rt"]["falling"]["ledger"][
        "max_step_nominal_residual"
    ] == pytest.approx(0.05)
    assert len(result["matched"]) == 12 and not result["unmatched"]
    assert (
        result["rt"]["rising"]["residuals"]["transported"]["peak_signed_residual"]
        == -0.01
    )
    assert (
        len(list(csv.DictReader((output / "history.csv").read_text().splitlines())))
        == 192
    )
    assert (
        len(list(csv.DictReader((output / "response.csv").read_text().splitlines())))
        == 48
    )
    assert (output / "comparison.pdf").read_bytes().startswith(b"%PDF")
    m = equal._read(rt / "inputs/falling/input_manifest.json")
    state = build.read_output(rt / "falling/native_output.bin")
    history = equal._load(stock)[1]["falling"][0]
    # A cell permutation preserves total nuclei and must still fail.
    history.capacity[1] = history.capacity[1, ::-1].copy()
    m["capacity_sha256"] = equal.inputs.array_hash(history.capacity)
    with pytest.raises(ValueError, match="cell-wise"):
        equal._check_rt(state, m, history)
    m["steps"][1]["total_nuclei"] *= 1.01
    with pytest.raises(ValueError, match="total nuclei"):
        runner.validate_output(state, m)
    with (rt / "rising/native_output.bin").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="Changed RT"):
        equal.report(es=stock, rt=rt, output=tmp_path / "retry")
    with (stock / "falling/z20.npz").open("ab") as f:
        f.write(b"changed")
    with pytest.raises(ValueError, match="ES receipt"):
        equal._load(stock)
