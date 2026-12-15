"""Integration tests for true catalog preparation and a simulated MPI execution."""

import json
import os
from pathlib import Path

import numpy as np
import pytest

from research.c2ray_teacher import build, runner
from research.c2ray_teacher.runner import _launch as launch_mpi
from research.pc_transfer_emulator.photon_accounting import c2ray_catalog as catalog
from research.pc_transfer_emulator.photon_accounting import (
    c2ray_catalog_control as experiment,
)
from research.pc_transfer_emulator.photon_accounting import c2ray_matched as adapted
from research.pc_transfer_emulator.photon_accounting import (
    island_validation_data as panel,
)
from research.pc_transfer_emulator.photon_accounting.test_c2ray_matched import (
    archives as archives,  # noqa: PLC0414 - shared pytest fixture
)
from research.pc_transfer_emulator.photon_accounting.test_c2ray_original import (
    _compile,
    _output,
)
from research.pc_transfer_emulator.photon_accounting.test_c2ray_original import (
    simulation as simulation,  # noqa: PLC0414 - shared pytest fixture
)


def _fake_catalog_build(upstream, folder, **kwargs):
    assert kwargs.pop("catalog") is True and kwargs["pristine"]
    path = _compile(upstream, folder, **kwargs)
    metadata = folder / "build_manifest.json"
    record = json.loads(metadata.read_text())
    record.update(
        input_driver="catalog_driver.F90",
        driver_sha256=build.sha256(build.HERE / "catalog_driver.F90"),
    )
    runner._write_json(metadata, record)
    (folder / "runtime/results").mkdir(parents=True)
    return path


def _fake_mpi(command, *, cwd, corrupt=False, **kwargs):
    assert command[-2] == "data" and (cwd / "data").is_symlink()
    assert not any("input.bin" in str(x) for x in command)
    data = cwd / "data"
    results = cwd / "results"
    sidecar = {
        "stage": "native_initialized",
        "blackbody_temperature_K": 50000,
        "clumping_factor": 1,
        "sed_table_photons_over_nominal": 1.0,
        "sed_transport_photons_over_nominal": 1.0,
        "sed_omitted_tail_photons_over_nominal": 0.0,
    }
    runner._write_json(results / "native_initialization.json", sidecar)
    times = np.loadtxt(data / "history.dat", skiprows=2, ndmin=2)
    steps = []
    with (results / "sources_read.dat").open("x") as track:
        for j, (dt, mid, box, _) in enumerate(times, 1):
            rows = np.loadtxt(data / f"s{j:03d}/test_sources.dat", skiprows=1, ndmin=2)
            gas = np.loadtxt(data / f"gas{j:03d}.dat")
            density = np.zeros((16,) * 3)
            density[tuple(gas[:, :3].astype(int).T - 1)] = gas[:, 3]
            steps.append(((dt, mid, box), density, rows[:, 3].copy()))
            if corrupt and j == 1:
                rows[0, 3] *= 1.03
            for row in rows:
                print(j, *row, file=track)
    _output(Path(command[-1]), steps, int(rows[0, 0]), None)


def _use_raw_fixture(monkeypatch):
    # The paired fixture authenticates its own 32³ raw archives.
    rows = adapted.inputs.audit_rows(107031)
    monkeypatch.setattr(catalog, "NATIVE", 32)
    monkeypatch.setattr(catalog, "_audit", lambda: (panel.EPOCHS, rows))


@pytest.mark.parametrize("archives", [panel.EPOCHS], indirect=True)
def test_all_catalog_steps_with_no_second_binary_launch(
    simulation, tmp_path, monkeypatch
):
    root, calls, _ = simulation
    pilot = tmp_path / "pilot"
    adapted.run(matched=root, upstream=tmp_path, output=pilot)
    _use_raw_fixture(monkeypatch)
    monkeypatch.setattr(build, "build_backend", _fake_catalog_build)
    monkeypatch.setattr(runner, "_launch", launch_mpi)
    monkeypatch.setattr(runner.shutil, "which", lambda x: x)
    monkeypatch.setattr(runner.subprocess, "run", _fake_mpi)
    out = tmp_path / "result"
    report = experiment.run(pilot=pilot, upstream=tmp_path, output=out)
    assert len(calls) == 2
    assert report["input_mode"] == "independent_catalog"
    assert report["fields_agree"] and report["inputs_agree"]
    assert report["power_total"] == 96
    assert report["max_reader_relative_error"] == 0
    audit = json.loads((out / "input_audit.json").read_text())
    assert audit["passed"] and audit["max_input_relative_error"] < 2e-12
    for arm, receipt in report["arms"].items():
        assert len(audit["input_comparison"][arm]) == 49
        assert len(audit["reader_comparison"][arm]) == 48
        assert receipt["input_sha256"] == audit["catalog_sha256"][arm]
        assert receipt["input_sha256"] != receipt["adapted_input_sha256"]
        assert (
            json.loads((out / arm / "summary.json").read_text())["timing"]["command"][
                -2
            ]
            == "data"
        )


@pytest.mark.parametrize("archives", [(20.0, 19.5, 8.0)], indirect=True)
@pytest.mark.parametrize("fault", ["rate", "position", "reader"])
def test_detect_different_injected_content(simulation, tmp_path, monkeypatch, fault):
    root, _, _ = simulation
    pilot = tmp_path / "pilot"
    adapted.run(matched=root, upstream=tmp_path, output=pilot)
    _use_raw_fixture(monkeypatch)
    generate = catalog.generate

    def corrupt_inputs(root, folder):
        config = generate(root, folder)
        path = folder / "rising/s001/test_sources.dat"
        table = np.loadtxt(path, skiprows=1, ndmin=2)
        if fault == "rate":
            table[0, 3] *= 1.02
        elif fault == "position":
            table[0, 0] += 1
        if fault != "reader":
            np.savetxt(path, table, header=str(len(table)), comments="")
        return config

    launches = []

    def mpi(*args, **kwargs):
        launches.append(1)
        _fake_mpi(*args, **kwargs, corrupt=True)

    monkeypatch.setattr(catalog, "generate", corrupt_inputs)
    monkeypatch.setattr(build, "build_backend", _fake_catalog_build)
    monkeypatch.setattr(runner, "_launch", launch_mpi)
    monkeypatch.setattr(runner.shutil, "which", lambda x: x)
    monkeypatch.setattr(runner.subprocess, "run", mpi)
    dest = tmp_path / "result"
    with pytest.raises(ValueError, match="Physical inputs|positions|readback"):
        experiment.run(pilot=pilot, upstream=tmp_path, output=dest)
    assert len(launches) == int(fault == "reader")
    assert not (dest / "summary.json").exists()
    audit = json.loads((dest / "input_audit.json").read_text())
    assert not audit["passed"] and "error" in audit


@pytest.mark.parametrize("archives", [(20.0, 19.5, 8.0)], indirect=True)
@pytest.mark.skipif(
    not os.getenv("C2RAY_TEST_UPSTREAM"), reason="Needs native upstream MPI build"
)
def test_native_catalog_control(archives, tmp_path, monkeypatch):
    upstream = Path(os.environ["C2RAY_TEST_UPSTREAM"])
    pilot = tmp_path / "pilot"
    adapted.run(matched=archives, upstream=upstream, output=pilot, workers=1)
    _use_raw_fixture(monkeypatch)
    result = experiment.run(
        pilot=pilot, upstream=upstream, output=tmp_path / "result", workers=1
    )
    assert result["inputs_agree"] and result["fields_agree"]


def test_dense_independent_inputs(tmp_path, monkeypatch):
    """Check all 4096 rates at all 48 epochs without running either RT solver."""
    rng = np.random.default_rng(20261215)
    epochs, rows = catalog._audit()
    targets = np.array([float(rows[z, "original_flat"]["mean_source"]) for z in epochs])
    maps = {arm: [] for arm in catalog.ARMS}
    gas = np.exp(0.6 * rng.normal(size=(128,) * 3))

    def synthetic(matched, arm, z, row):
        width = 0.7 if arm == "falling" else 1.3
        s = np.exp(width * rng.normal(size=gas.shape))
        s = (s * (float(row["mean_source"]) / s.mean())).astype("<f4")
        # The synthetic float32 realization has its own post-cast mean.
        row["mean_source"] = str(s.mean(dtype=np.float64))
        maps[arm].append(adapted.inputs._reduce(s, 16))
        return catalog._block_sums(s), gas if z == 8 else None

    monkeypatch.setattr(catalog, "_raw", synthetic)
    root = tmp_path / "catalogs"
    config = catalog.generate(tmp_path, root)
    for arm in catalog.ARMS:
        history = adapted.inputs.History(
            np.array(epochs),
            np.array(maps[arm]),
            adapted.inputs._reduce(gas, 16),
            targets,
            8.0,
        )
        binary = tmp_path / (arm + ".bin")
        manifest = adapted.inputs.prepare(history, binary, mode="matched", box_len=256)
        assert all(manifest[k] == v for k, v in config.items())
        errors = experiment._audit_inputs(root / arm, binary, manifest)
        assert manifest["source_count"] == 4096 and len(errors) == 49
        print(
            arm,
            {
                key: max(row[key] for row in errors)
                for key in ("clock_or_initial", "density", "luminosity")
            },
        )
        assert experiment._maximum(errors) < experiment.INPUT_RTOL
