"""Static 1L and 8L PBS preflight, split isolation and duplicate handling."""

import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from . import island_static_gadi as driver
from . import path_scan_report


def _fixture(tmp_path: Path, *, long_path: bool = False):
    base = tmp_path / (
        driver.COMPLETED_ANGULAR_COMMIT if long_path else driver.BASE_COMMIT
    )
    base.mkdir()
    for name in (
        "runtime.env",
        "compiler_path.txt",
        "native_source_path.txt",
        "python_path.txt",
    ):
        (tmp_path / name).touch()
    data = {"commit": base.name, "matched": str(tmp_path), "parent": str(tmp_path)}
    if long_path:
        scan = tmp_path / driver.angular_check.SCAN_COMMIT
        data.update(scan=str(scan), scan_commit=scan.name)
    driver._save(base / "campaign.json", data)
    for seed in (107097, 107137, 107031):
        z = 6.5 if long_path or seed == driver.TEST else 7.5
        for arm in ("falling", "rising"):
            folder = tmp_path / "native" / f"fid_{arm}" / f"seed{seed}" / f"z{z:g}"
            folder.mkdir(parents=True)
            (folder / "native.npz").touch()
            anchor = driver.teacher._anchor(seed, z, arm)
            arrays = {"c": "capacity", "s": anchor["source_sha256"]}
            driver._save(
                folder / "match.json",
                {
                    "seed": seed,
                    "z": z,
                    "scenario": f"fid_{arm}",
                    "archive_sha256": anchor["native_sha256"],
                    "target_archive_sha256": "target",
                    "initial_density_sha256": str(seed),
                },
            )
            driver._save(folder / "stock_receipt.json", {"array_sha256": arrays})
            if long_path:
                for order, path in [
                    (96, driver.angular_check.baseline_folder(scan, seed, z, arm)),
                    (384, base / f"seed{seed}_z{z:g}_{arm}_path8_d384"),
                ]:
                    _pair_field(path, seed, arm, order, arrays, anchor["native_sha256"])
                continue
            if seed != driver.TEST:
                continue
            dest = base / f"seed{seed}_z{z:g}_{arm}_production"
            dest.mkdir()
            row = {
                "identity": {
                    "settings": [1, 96, 32],
                    "case": dest.name,
                    "arrays": arrays,
                    "archive_sha256": anchor["native_sha256"],
                    "target_archive_sha256": "target",
                    "ic_sha256": str(seed),
                }
            }
            driver._save(
                dest / "result.json", {**row, "checksum": driver.teacher._checksum(row)}
            )
            for name in ("core.npz", "checkpoint.npz"):
                (dest / name).touch()
    return base


def test_static_plan_and_split(tmp_path, monkeypatch):
    """Only seed 107031 can receive a 1L field, and all six native digests must match."""
    base = _fixture(tmp_path)
    plan = driver._design(base, "revision")
    monkeypatch.setattr(driver.teacher.native, "read_match", lambda path: None)
    x = np.ones((4,) * 3)
    monkeypatch.setattr(driver.teacher, "_load", lambda *a: {"s": x, "c": x})
    monkeypatch.setattr(
        driver, "_record", lambda key, path: driver.teacher._read(path / "result.json")
    )
    monkeypatch.setattr(driver, "_slope_response", lambda *a: None)
    monkeypatch.setattr(driver, "_neutral", lambda *a: x)
    training, heldout = driver._inputs(plan)
    assert set(training) == {
        (seed, arm) for seed in (107097, 107137) for arm in ("rising", "falling")
    }
    assert set(heldout) == {"rising", "falling"}
    assert all(len(t) == 2 for t in training.values())
    assert all(len(t) == 3 for t in heldout.values())
    path = Path(plan["cases"][0]["native"]) / "match.json"
    driver._save(path, {**json.loads(path.read_text()), "archive_sha256": "changed"})
    with pytest.raises(ValueError, match="audit"):
        driver._design(base, "revision")


def test_static_missing_checkpoint(tmp_path):
    """Fail before submitting any queued work when a required teacher is absent."""
    base = _fixture(tmp_path)
    (base / "seed107031_z6.5_rising_production/checkpoint.npz").unlink()
    with pytest.raises(FileNotFoundError, match="checkpoint"):
        driver._design(base, "revision")


@pytest.mark.parametrize("periods", [1, 8])
def test_static_single_allocation(tmp_path, monkeypatch, periods):
    """Rerunning submit neither duplicates a live job nor repeats a completed one."""
    work = tmp_path / "revision"
    script = Path(__file__).with_name("run_static_gadi.sh").read_text()
    assert "#PBS -l ncpus=32," in script
    assert "#PBS -m n" in script
    assert "depend=" not in script
    monkeypatch.setattr(driver.subprocess, "check_output", lambda *a, **kw: script)
    monkeypatch.setattr(driver, "current_job", lambda record: record["job_id"])
    monkeypatch.setenv("PC_STATIC_PROJECT", "demo77")
    jobs = []

    def fake_pbs(args, **kw):
        assert args[:5] == ["qsub", "-m", "n", "-P", "demo77"]
        assert "storage=gdata/demo77+scratch/demo77" in args
        assert ("walltime=08:00:00" if periods == 8 else "walltime=02:00:00") in args
        assert kw["input"] == script
        assert not any("depend" in value for value in args)
        jobs.append(args)
        return SimpleNamespace(returncode=0, stdout="12345.gadi-pbs")

    monkeypatch.setattr(driver, "_pbs", fake_pbs)
    plan = {"parent": "existing", "periods": periods}
    driver._submit(work, plan)
    driver._submit(work, plan)
    monkeypatch.setattr(driver, "current_job", lambda _: None)
    driver._save(work / "summary.json", {})
    driver._submit(work, plan)
    assert len(jobs) == 1


def test_no_login_worker(tmp_path, monkeypatch):
    """The compute entry point refuses a login process."""
    monkeypatch.delenv("PBS_JOBID", raising=False)
    with pytest.raises(RuntimeError, match="PBS"):
        driver._worker(tmp_path)


def _pair_field(path: Path, seed: int, arm: str, order: int, arrays: dict, digest: str):
    """Write a signed miniature final checkpoint for the actual angular reader."""
    identity = {
        "seed": seed,
        "z": 6.5,
        "slope": arm,
        "archive_sha256": digest,
        "arrays": arrays,
        "ic_sha256": str(seed),
        "target_archive_sha256": "target",
        "commit": path.parent.name,
        "case": path.name,
        "settings": [8, order, 32],
        "kernel": "same",
        "periodic_storage": "fundamental_box",
        "variant": "path8" if order == 96 else "path8_d384",
    }
    ionized = np.full((4,) * 3, order / 1024)
    core = np.packbits(1.0 - ionized > 0.9)
    mean = float(1.0 - ionized.mean())
    state = {
        "identity": identity,
        "ions_sha256": driver.teacher._digest(ionized),
        "completed": 32,
        "escaped": mean * ionized.size,
        "pending": 0.0,
    }
    row = {
        "identity": identity,
        "core_sha256": driver.teacher._digest(core),
        "strong_neutral_cells": int(np.unpackbits(core).sum()),
        "xHI_volume": mean,
        "xHI_mass": mean,
        "mean_B": mean,
        "emitted_per_H": 1.0,
        "pending_per_H": 0.0,
        "boundary_per_H": mean,
        "relative_photon_residual": 0.0,
    }
    driver.teacher.archive(path / "core.npz", core=core)
    driver.teacher.archive(
        path / "checkpoint.npz",
        ions=ionized,
        state=json.dumps({**state, "checksum": driver.teacher._checksum(state)}),
    )
    driver._save(
        path / "result.json", {**row, "checksum": driver.teacher._checksum(row)}
    )


def test_static_8l_angular_pairs(tmp_path, monkeypatch):
    """Read all six verified pairs, preserving order and rejecting mismatched directions."""
    base = _fixture(tmp_path, long_path=True)
    plan = driver._design(base, "revision", long_path=True)
    monkeypatch.setitem(path_scan_report.GEOMETRY, "dimension", 4)
    monkeypatch.setattr(
        driver.teacher.native,
        "read_match",
        lambda folder: json.loads((folder / "match.json").read_text()),
    )
    x = np.ones((4,) * 3)
    for module in (driver.teacher, driver.angular_checkpoint):
        monkeypatch.setattr(module, "_load", lambda *args: {"s": x, "c": x})
    cases = driver._inputs_8l(plan)
    assert len(cases) == 6
    for s, c, y96, y384 in cases.values():
        np.testing.assert_array_equal(s, x)
        np.testing.assert_array_equal(c, x)
        np.testing.assert_array_equal(y96, 1 - 96 / 1024)
        np.testing.assert_array_equal(y384, 1 - 384 / 1024)
    path = Path(plan["cases"][0]["teacher384"]) / "result.json"
    row = driver.teacher._read(path)
    row["identity"]["settings"] = [8, 96, 32]
    driver._save(path, {**row, "checksum": driver.teacher._checksum(row)})
    with pytest.raises(ValueError, match="matching 8L"):
        driver._design(base, "revision", long_path=True)


def test_static_8l_status_separate(tmp_path, monkeypatch, capsys):
    """The new command leaves the original output tree untouched."""
    monkeypatch.setattr(driver.sys, "argv", ["driver", "status-8l"])
    monkeypatch.setattr(
        driver.subprocess, "check_output", lambda *a, **kw: "the-commit"
    )
    monkeypatch.setenv("PC_STATIC_RUNS", str(tmp_path))
    monkeypatch.delenv("PC_STATIC_8L_ROOT", raising=False)
    monkeypatch.setenv("PC_STATIC_ROOT", str(tmp_path))
    driver.main()
    assert json.loads(capsys.readouterr().out)["directory"] == str(
        tmp_path / "pc_static_L256_8L_v1/the-commit"
    )
