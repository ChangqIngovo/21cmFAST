"""Test the matched control with real input and output codecs and a stub MPI call."""

import csv
import json
import os
import struct
from pathlib import Path

import numpy as np
import pytest

from research.c2ray_teacher import build, runner
from research.pc_transfer_emulator.photon_accounting import c2ray_matched as adapted
from research.pc_transfer_emulator.photon_accounting import c2ray_original as original
from research.pc_transfer_emulator.photon_accounting.test_c2ray_matched import (
    _decode,
)
from research.pc_transfer_emulator.photon_accounting.test_c2ray_matched import (
    archives as archives,  # noqa: PLC0414 - re-export the shared pytest fixture
)


def _compile(
    upstream,
    output_dir,
    *,
    diagnostics=True,
    pristine=False,
    transport="native",
    portable_logging=False,
    mpi=True,
    **kwargs,
):
    assert transport == "native" and mpi
    assert diagnostics == portable_logging == (not pristine)
    output_dir.mkdir()
    flags = ["mpifort", "-O2", "-DMPI"]
    if diagnostics:
        flags.append("-DC2_DIAGNOSTICS")
    locked = {"code/sed_parameters.f90": "original"}
    manifest = {
        **{
            k: kwargs[k]
            for k in ("dimension", "omega_m", "omega_b", "h", "helium_number_fraction")
        },
        "upstream_commit": build.UPSTREAM_COMMIT,
        "mpi": True,
        "transport": transport,
        "pristine": pristine,
        "configuration_sha256": {
            "sizes.f90": "mesh",
            "cosmoparms.f90": "cosmo",
            "abundances.f90": "He",
        },
        "compiler_version": "mock",
        "compiled_upstream_sha256": locked
        if pristine
        else {"code/sed_parameters.f90": "configured"},
        "pristine_upstream_sha256": locked,
        "numerical_sources_unchanged": pristine,
        "diagnostics_enabled": diagnostics,
        "logging_format_patch": {"enabled": portable_logging},
        "runtime_physics_configuration": {"enabled": not pristine},
        "commands": [
            [*flags, "-c", "file.f90"],
            [*flags, *(["-DC2_PRISTINE"] if pristine else []), "-c", "driver.F90"],
        ],
    }
    runner._write_json(output_dir / "build_manifest.json", manifest)
    return output_dir / "c2ray_teacher"


def _output(path, steps, source_x, change):
    """Use distinct synthetic states per source position and one neutral grid."""
    elapsed = 0.0
    events = []
    with path.open("xb") as f:
        f.write(b"C2RTOUT1")
        f.write(
            struct.pack(
                "<4i", 16, len(steps), len(build.FIELD_NAMES), len(build.META_NAMES)
            )
        )
        for j, ((dt, z, box), gas, q) in enumerate(steps):
            elapsed += dt
            photons = float(q.sum() * dt)
            meta = {
                "dt_seconds": dt,
                "redshift_mid": z,
                "proper_box_cm": box,
                "emitted_photons": photons,
                "time_seconds": elapsed,
            }
            np.array([meta.get(k, 0.0) for k in build.META_NAMES], dtype="<f8").tofile(
                f
            )
            fields = {name: np.zeros_like(gas) for name in build.FIELD_NAMES}
            fields["density_total_cm3"] = gas
            fields["temperature_K"].fill(100.0)
            fields["xHII"].fill(0.6 * (j + 1) / len(steps) + source_x / 50)
            fields["xHII"][3, 4, 5] = 0.01
            if change and j == 1:
                fields[change][3, 4, 5] += 0.2
            for key in build.FIELD_NAMES:
                fields[key].astype("<f8").ravel(order="F").tofile(f)
            events.append(
                {
                    "nominal_emitted_photons": photons,
                    "transported_emitted_photons": photons,
                    "primary_absorptions": photons,
                    "boundary_outflow_photons": 0.0,
                    "lls_loss_photons": 0.0,
                }
            )
    return events


@pytest.fixture
def simulation(monkeypatch, archives):
    calls = []
    settings = {}

    def launch(executable, binary, dest, workers):
        record = json.loads((executable.parent / "build_manifest.json").read_text())
        pristine = record["pristine"]
        calls.append((pristine, dest.name, build.sha256(binary)))
        dest.mkdir()
        initial, positions, _, steps = _decode(binary)
        raw = dest / "native_output.bin"
        change = settings.get("field") if pristine and dest.name == "rising" else None
        events = _output(raw, steps, int(positions[0, 0]), change)
        state = build.read_output(raw)
        if not pristine or settings.get("extra_counters"):
            state["transport_diagnostics"] = {
                "steps": events,
                "cumulative": {},
                "counter_integrity_passed": True,
            }
        ranks, threads = runner.parallel_layout(workers)
        timing = {
            "workers": workers,
            "mpi_ranks": ranks,
            "omp_threads": threads,
            "seconds": 1.0 if pristine else 2.0,
            "sed_table_photons_over_nominal": 1.0,
            "sed_transport_photons_over_nominal": 1.0,
            "sed_omitted_tail_photons_over_nominal": 0.0,
            "physical_controls": {
                "blackbody_temperature_K": float(initial[6]),
                "clumping_factor": float(initial[7]),
            },
            "command": ["mpirun", str(executable), str(binary), str(raw)],
        }
        if pristine:
            timing.update(settings.get("timing", {}))
        return state, timing

    monkeypatch.setattr(runner, "build_backend", _compile)
    monkeypatch.setattr(build, "build_backend", _compile)
    monkeypatch.setattr(runner, "_launch", launch)
    if 8.0 not in original.panel.EPOCHS:
        monkeypatch.setattr(original, "REFERENCE_Z", 19.0)
    monkeypatch.setenv("PC_C2RAY_REVISION", "fbe1124c576719c86b37d92b58e785e42f28e274")
    return archives, calls, settings


@pytest.mark.parametrize("archives", [original.panel.EPOCHS], indirect=True)
def test_pilot_schedule_and_paired_digests(simulation, tmp_path):
    """Use all pilot redshifts with synthetic source and gas grids."""
    root, calls, _ = simulation
    dest = tmp_path / "full"
    report = original.run(matched=root, upstream=tmp_path, output=dest)
    assert report["epochs_per_arm"] == 48 and report["fields_agree"]
    assert report["power_total"] == 96
    assert [call[1:] for call in calls[:2]] == [call[1:] for call in calls[2:]]
    with (dest / "response_comparison.csv").open() as stream:
        response = list(csv.DictReader(stream))
    assert tuple(float(r["z"]) for r in response) == original.panel.EPOCHS
    assert all(float(r["delta_mass_pp"]) == 0 for r in response)


def test_same_inputs_across_builds_and_read_only_reuse(simulation, tmp_path):
    root, calls, _ = simulation
    dest = tmp_path / "both"
    report = original.run(matched=root, upstream=tmp_path, output=dest)
    assert report["complete"] and report["fields_agree"]
    assert report["original_ledger_passed"] is None
    assert report["power_passed"] == report["power_total"] == 6
    assert json.loads((dest / "overview.json").read_text()) == {
        k: v for k, v in report.items() if k != "arms"
    }
    assert report["max_abs_delta_volume_response_pp"] == 0.0
    assert json.loads((dest / "summary.json").read_text()) == report
    with (dest / "matched_ratio_comparison.csv").open() as stream:
        ratios = list(csv.DictReader(stream))
    available = [r for r in ratios if r["target_xHI_volume"] == "0.5"]
    assert available and all(float(r["delta_R"]) == 0 for r in available)
    assert all(
        not r["original_R"] and not r["delta_R"]
        for r in ratios
        if r["target_xHI_volume"] == "0.9"
    )
    with (dest / "comparison.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == 6
    with (dest / "response.csv").open() as stream:
        response = list(csv.DictReader(stream))
    assert len(response) == 3
    for row in response:
        # The source shifts one site along x. One neutral grid stays fixed.
        assert float(row["volume_response_pp"]) == pytest.approx(-2 * (1 - 1 / 16**3))
    pilot = dest / "adapted"
    expected = []
    for arm in ("falling", "rising"):
        digest = build.sha256(pilot / "inputs" / arm / "input.bin")
        assert report["arms"][arm]["input_sha256"] == digest
        expected.append((True, arm, digest))
        assert not (dest / arm / "transport.json").exists()
        assert json.loads((dest / arm / "summary.json").read_text())["ledger"] is None
        assert (pilot / arm / "transport.json").is_file()
    assert expected[0][2] != expected[1][2]
    assert calls == [(False, arm, h) for _, arm, h in expected] + expected

    def pilot_snapshot():
        return {
            p: (p.stat().st_mtime_ns, build.sha256(p))
            for p in pilot.rglob("*")
            if p.is_file()
        }

    before = pilot_snapshot()
    calls.clear()
    original.run(pilot=pilot, upstream=tmp_path, output=tmp_path / "reuse")
    assert calls == expected
    assert pilot_snapshot() == before


@pytest.mark.parametrize("field", ["xHII", "temperature_K", "xHeIII", "Gamma_HI_s"])
def test_distinguish_completed_and_equal(simulation, tmp_path, field):
    root, _, settings = simulation
    settings["field"] = field
    report = original.run(matched=root, upstream=tmp_path, output=tmp_path / "both")
    assert report["complete"] and not report["fields_agree"]
    assert report["arms"]["falling"]["comparison"]["passed"]
    if field == "xHII":
        assert report["changed_neutral_grids"] == report["false_islands"] == 1
        assert report["missed_islands"] == 0
        assert report["max_abs_delta_xHI"] == pytest.approx(0.2)
        with (tmp_path / "both/response_comparison.csv").open() as stream:
            row = list(csv.DictReader(stream))[1]
        assert float(row["delta_volume_pp"]) == pytest.approx(20 / 16**3)
    else:
        assert report["max_abs_delta_xHI"] == 0


def test_power_reference_and_undefined_shells():
    gas = np.ones((16,) * 3)
    x = np.zeros_like(gas)
    x[1, 2, 3] = 1.0
    p = original._power(x, x / 2, gas, 256)
    assert p["max_raw_error_pct"] == pytest.approx(75.0)
    assert p["max_normalized_error_pct"] == pytest.approx(0.0)
    assert not p["both_primary_pass_5pct"]
    p = original._power(0 * x, x, gas, 256)
    assert p["raw_defined"] == p["normalized_defined"] == 0
    assert p["both_primary_pass_5pct"] is None


def test_rate_tolerance_uses_each_epoch():
    fields = {k: np.ones((2, 16, 16, 16)) for k in build.FIELD_NAMES}
    fields["Gamma_HI_s"][0] = 1e-25
    copy = {k: v.copy() for k, v in fields.items()}
    copy["Gamma_HI_s"][0] *= 2
    steps = [{"native_totrec": 0}] * 2
    checks, rows = original._compare(
        "falling",
        {"fields": fields, "steps": steps},
        {"fields": copy, "steps": steps},
        np.ones((16,) * 3),
        {"steps": [{"redshift_end": z} for z in [12, 6]], "box_len_cMpc": 256},
    )
    assert not checks["passed"]
    assert checks["fields"]["Gamma_HI_s"]["failed_epochs"] == 1
    assert [r["fields_outside_tolerance"] for r in rows] == ["Gamma_HI_s", ""]


@pytest.mark.parametrize(
    "file",
    [
        "inputs/rising/input.bin",
        "inputs/rising/source.npz",
        "rising/native_output.bin",
        "rising/xHI.npz",
    ],
)
def test_reject_mutated_pilot_before_launch(simulation, tmp_path, file):
    root, calls, _ = simulation
    pilot = tmp_path / "pilot"
    adapted.run(matched=root, output=pilot, upstream=tmp_path, reference_z=19.0)
    calls.clear()
    with (pilot / file).open("ab") as stream:
        stream.write(b"stale")
    with pytest.raises(ValueError):
        original.run(pilot=pilot, upstream=tmp_path, output=tmp_path / "bad")
    assert not calls and not (tmp_path / "bad/summary.json").exists()


@pytest.mark.parametrize(
    "key", ["configuration_sha256", "compiler_version", "pristine_upstream_sha256"]
)
def test_require_same_configuration(simulation, tmp_path, key):
    root, calls, _ = simulation
    pilot = tmp_path / "pilot"
    adapted.run(matched=root, output=pilot, upstream=tmp_path, reference_z=19.0)
    calls.clear()
    path = pilot / "build/build_manifest.json"
    record = json.loads(path.read_text())
    record[key] = "other"
    runner._write_json(path, record)
    with pytest.raises(ValueError, match=key):
        original.run(pilot=pilot, upstream=tmp_path, output=tmp_path / "bad")
    assert not calls


@pytest.mark.parametrize(
    "mismatch",
    [
        {"extra_counters": True},
        {"timing": {"omp_threads": 4}},
        {
            "timing": {
                "physical_controls": {
                    "blackbody_temperature_K": 50000.0,
                    "clumping_factor": 2.0,
                }
            }
        },
        {"timing": {"sed_table_photons_over_nominal": 1.1}},
    ],
)
def test_reject_inconsistent_native_runtime(simulation, tmp_path, mismatch):
    root, _, settings = simulation
    settings.update(mismatch)
    dest = tmp_path / "invalid"
    with pytest.raises(ValueError):
        original.run(matched=root, upstream=tmp_path, output=dest)
    assert not (dest / "summary.json").exists()


@pytest.mark.skipif(
    not os.getenv("C2RAY_TEST_UPSTREAM"),
    reason="Set C2RAY_TEST_UPSTREAM for the two native builds",
)
def test_native_control_smoke(archives, tmp_path, monkeypatch):
    """Exercise both actual executables on a short, synthetic paired history."""
    monkeypatch.setattr(original, "REFERENCE_Z", 19.0)
    report = original.run(
        matched=archives,
        upstream=Path(os.environ["C2RAY_TEST_UPSTREAM"]),
        output=tmp_path / "native-control",
        workers=1,
    )
    assert report["complete"] and report["fields_agree"]
    assert report["original_ledger_passed"] is None
