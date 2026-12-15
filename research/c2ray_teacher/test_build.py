"""Contract tests for the untouched native C2-Ray backend."""

import json
import shutil
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from research.c2ray_teacher import build
from research.c2ray_teacher.build import (
    FIELD_NAMES,
    META_NAMES,
    _patch_log_format,
    _runtime_physics_configuration,
    read_output,
    validate_configuration,
)

COSMOLOGY = {
    "dimension": 16,
    "helium_number_fraction": 0.074,
    "omega_m": 0.3,
    "omega_b": 0.048,
    "h": 0.7,
}


@pytest.mark.parametrize(
    "options",
    [
        {"diagnostics": True},
        {"diagnostics": False, "portable_logging": True},
        {"diagnostics": False, "transport": "conservative_rays"},
    ],
)
def test_pristine_rejects_source_edits(tmp_path, options):
    with pytest.raises(ValueError, match="pristine"):
        build.build_backend(
            tmp_path, tmp_path / "out", pristine=True, **COSMOLOGY, **options
        )


@pytest.fixture
def mock_upstream(tmp_path, monkeypatch):
    """Exercise source staging and manifests without requiring a Fortran compiler."""
    source = tmp_path / "source"
    (source / "code").mkdir(parents=True)
    (source / "tables").mkdir()
    files = {
        "code/mpi.F90": "module my_mpi\nend module\n",
        "code/abundances.f90": "  real(kind=dp),public,parameter :: abu_he=0.07\n",
        "code/cosmoparms.f90": "".join(
            f"parameter :: {key}=0.5\n" for key in ("h", "Omega0", "Omega_B")
        ),
        "code/sed_parameters.f90": "real(kind=dp),parameter :: T_eff_nominal=5.0e4\n",
    }
    for name, content in files.items():
        (source / name).write_text(content)
    lock = {name: build.sha256(source / name) for name in files}
    (tmp_path / "upstream_lock.json").write_text(json.dumps({"files": lock}))
    shutil.copyfile(build.HERE / "driver.F90", tmp_path / "driver.F90")
    shutil.copyfile(build.HERE / "catalog_driver.F90", tmp_path / "catalog_driver.F90")
    monkeypatch.setattr(build, "HERE", tmp_path)
    monkeypatch.setattr(build, "SOURCES", ("sed_parameters.f90",))

    def mock_compile(command, cwd, **kwargs):
        (cwd / command[-1]).touch()

    monkeypatch.setattr(subprocess, "run", mock_compile)
    monkeypatch.setattr(subprocess, "check_output", lambda *a, **kw: "mock compiler")
    return source


def test_pristine_manifest_tracks_actual_source_bytes(mock_upstream, tmp_path):
    configs = []
    for pristine in (True, False):
        output = tmp_path / str(pristine)
        build.build_backend(
            mock_upstream,
            output,
            compiler="mock",
            diagnostics=False,
            pristine=pristine,
            **COSMOLOGY,
        )
        data = json.loads((output / "build_manifest.json").read_text())
        configs.append(data["configuration_sha256"])
        assert data["pristine"] is pristine
        assert data["numerical_sources_unchanged"] is pristine
        assert data["runtime_physics_input_supported"] is not pristine
        assert data["runtime_physics_configuration"]["enabled"] is not pristine
        same = data["compiled_upstream_sha256"] == data["pristine_upstream_sha256"]
        assert same is pristine
        assert (output / "runtime_physics_configuration.patch").exists() is not pristine
        driver = str(output / "driver.F90")
        for command in data["commands"]:
            assert ("-DC2_PRISTINE" in command) == (pristine and driver in command)
    assert configs[0] == configs[1]


def test_catalog_uses_its_own_main_and_pristine_modules(mock_upstream, tmp_path):
    out = tmp_path / "catalog"
    with pytest.raises(ValueError, match="pristine"):
        build.build_backend(mock_upstream, out, catalog=True, **COSMOLOGY)
    build.build_backend(
        mock_upstream, out, compiler="mock", diagnostics=False, pristine=True,
        catalog=True, **COSMOLOGY
    )
    record = json.loads((out / "build_manifest.json").read_text())
    assert record["numerical_sources_unchanged"]
    assert record["input_driver"] == "catalog_driver.F90"
    assert not (out / "driver.F90").exists()
    main = out / "catalog_driver.F90"
    assert any(str(main) in args for args in record["commands"])
    assert "call source_properties(" in main.read_text().lower()
    assert "C2RTHHE" not in main.read_text()


def test_pristine_rejects_build_copy_drift(mock_upstream, tmp_path, monkeypatch):
    copy = build._configured_sources

    def changed(native, *args):
        (native / "code/mpi.F90").write_text("! Changed after verification\n")
        return copy(native, *args)

    monkeypatch.setattr(build, "_configured_sources", changed)
    with pytest.raises(RuntimeError, match="upstream lock"):
        build.build_backend(
            mock_upstream,
            tmp_path / "out",
            compiler="mock",
            pristine=True,
            diagnostics=False,
            **COSMOLOGY,
        )


@pytest.mark.skipif(not shutil.which("cpp"), reason="Requires the C preprocessor")
def test_pristine_driver_checks_native_controls_without_overrides():
    source = subprocess.check_output(
        ["cpp", "-traditional-cpp", "-P", "-DC2_PRISTINE", build.HERE / "driver.F90"],
        text=True,
    )
    assert "T_eff_nominal=physical_controls" not in source
    assert "clumping=real(physical_controls" not in source
    assert "physical_controls(1)/=T_eff_nominal" in source
    assert source.index("call set_clumping(zred)") < source.index(
        "physical_controls(2)/=real(clumping,dp)"
    )
    assert "call diag_write_step" not in source


def test_runtime_sed_configuration_preserves_default_and_equations(tmp_path):
    """Expose a configuration value without modifying its default or SED formula."""
    code = tmp_path / "code"
    code.mkdir()
    source = code / "sed_parameters.f90"
    original = "  real(kind=dp),parameter :: T_eff_nominal=5.0e4 ! Kelvin\n"
    source.write_text(original)
    record = _runtime_physics_configuration(code, tmp_path / "physics.patch")
    assert source.read_text() == original.replace(",parameter", "")
    assert record["numerical_expressions_changed"] is False
    with pytest.raises(ValueError, match="anchor"):
        _runtime_physics_configuration(code, tmp_path / "again.patch")


def test_logging_format_patch_is_guarded_and_only_changes_descriptor(tmp_path):
    """A malformed log FORMAT must not prevent genuine transport execution."""
    code = tmp_path / "code"
    code.mkdir()
    source = code / "radiation_sed_parameters.f90"
    original = "write(logf,'(A,A,A(ES12.5),A//)') label, value\n"
    source.write_text(original)
    record = _patch_log_format(code, tmp_path / "logging.patch")
    assert source.read_text() == original.replace("A(ES12.5)", "A,(ES12.5)")
    assert record["numerical_expressions_changed"] is False
    hashes = record["files"]["code/radiation_sed_parameters.f90"]
    assert hashes["before_sha256"] != hashes["after_sha256"]
    assert "-write" in (tmp_path / "logging.patch").read_text()
    with pytest.raises(ValueError, match="anchor"):
        _patch_log_format(code, tmp_path / "again.patch")


def test_grid_rejects_upstream_zero_convergence_threshold():
    """Reject grids whose native convergence threshold would be zero."""
    with pytest.raises(ValueError, match="16"):
        validate_configuration(8, 0.074, 0.3, 0.048, 0.7)


def test_output_contract_and_truncation(tmp_path: Path):
    """Decode field axes correctly and never accept partial outputs."""
    path = tmp_path / "out.bin"
    with path.open("wb") as stream:
        stream.write(b"C2RTOUT1")
        stream.write(struct.pack("<4i", 2, 1, len(FIELD_NAMES), len(META_NAMES)))
        np.arange(len(META_NAMES), dtype="<f8").tofile(stream)
        for field in range(len(FIELD_NAMES)):
            (np.arange(8, dtype="<f8") + 100 * field).tofile(stream)
    output = read_output(path)
    assert output["dimension"] == 2
    assert output["steps"][0][META_NAMES[3]] == 3
    assert output["fields"][FIELD_NAMES[1]][0, 1, 0, 0] == 101
    path.write_bytes(path.read_bytes()[:-1])
    with pytest.raises(ValueError, match="size"):
        read_output(path)


def test_large_output_offsets_do_not_overflow_int32(tmp_path: Path) -> None:
    """A sparse >2 GiB fixture exercises offsets without writing dense data."""
    path = tmp_path / "large.bin"
    n, steps = 272, 2
    expected = 24 + 8 * steps * (len(META_NAMES) + len(FIELD_NAMES) * n**3)
    with path.open("wb") as stream:
        stream.write(b"C2RTOUT1")
        stream.write(struct.pack("<4i", n, steps, len(FIELD_NAMES), len(META_NAMES)))
        stream.truncate(expected)
        stream.seek(expected - 8)
        stream.write(struct.pack("<d", 0.125))
    result = read_output(path)
    assert result["fields"][FIELD_NAMES[-1]][-1, -1, -1, -1] == 0.125
