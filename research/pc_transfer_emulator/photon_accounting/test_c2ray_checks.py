"""Test the complete validation workflow with synthetic files and a stand-in solver."""

import csv
import json
import os

import numpy as np
import pytest

from research.c2ray_teacher import runner

from . import c2ray_checks as checks
from . import c2ray_equal as equal
from . import c2ray_equal_es as es
from .test_c2ray_equal import _launch
from .test_c2ray_equal_es import _stub
from .test_c2ray_matched import _decode


def _fake(exe, path, dest, workers):
    state, timing = _launch(exe, path, dest, workers)
    diag = dest / "native_diagnostics"
    diag.mkdir()
    timing["physical_controls"]["clumping_factor"] = float(_decode(path)[0][-1])
    timing.update({checks.TABLE: 1.02, checks.RATIO: 1.015})
    init = dict(
        stage="native_initialized",
        sed_omitted_tail_photons_over_nominal=0.005,
        **timing["physical_controls"],
    )
    init.update({k: timing[k] for k in (checks.TABLE, checks.RATIO)})
    (dest / "native.log").write_text("")
    runner._write_json(diag / "native_initialization.json", init)
    raw = diag / "transport_diagnostics.jsonl"
    with raw.open("w") as f:
        for i, native in enumerate(state["steps"]):
            nominal = native["emitted_photons"]
            count = nominal * 1.015 * (1 + (-1) ** i * 0.0625)
            record = {
                "schema_version": 1,
                "step": i + 1,
                "recorded_cell_visits": 42,
                "final_transport_iteration": 3,
                "time_seconds": native["time_seconds"],
                "dt_seconds": native["dt_seconds"],
                "nominal_emitted_photons": nominal,
                "table_emitted_photons": nominal * 1.02,
                "primary_absorptions": count,
                "primary_absorptions_by_species": [count, 0, 0],
                "secondary_ionizations": nominal * 0.25,
                "secondary_ionizations_by_species": [nominal * 0.25, 0, 0],
                "boundary_outflow_photons": 0,
                "native_boundary_outflow_photons": 0,
                "lls_loss_photons": 0,
                "transport_fraction_max_abs_change": 0,
                "transport_fraction_max_relative_change": 0,
                "transport_rate_product_ionizations": count + nominal * 0.25,
                "postchemistry_rate_product_ionizations": count + nominal * 0.25,
            }
            print(json.dumps(record), file=f)
    state["transport_diagnostics"] = runner.read_transport_diagnostics(
        raw, state, 1.02, active_spectral_ratio=1.015
    )
    return state, timing


@pytest.fixture
def archive(tmp_path, monkeypatch):
    if os.getenv("C2_TEST_FULL_CLOCK") != "1":
        monkeypatch.setattr(es.panel, "EPOCHS", (20.0, 8.0, 6.35, 3.0))
    monkeypatch.setenv("PC_C2RAY_REVISION", "reference")
    _stub(monkeypatch)
    monkeypatch.setattr(runner, "_build", lambda *_: None)
    monkeypatch.setattr(runner, "_launch", _fake)
    base = tmp_path / "old"
    es.run(output=base / "es", workers=1)
    equal.simulate(es=base / "es", rt=base / "rt", upstream=tmp_path)
    monkeypatch.setenv("PC_C2RAY_REVISION", "check")
    return base


def test_archive_ledger_cancellation_and_independent_readback(
    archive, tmp_path, monkeypatch
):
    monkeypatch.setattr(
        runner, "_launch", lambda *_: pytest.fail("Audit relaunched RT")
    )
    dest = tmp_path / "audit"
    checks.run(original=archive, output=dest, task="audit")
    summary = equal._read(dest / "summary.json")
    assert summary["requested_runs_complete"] and summary["audit_only"]
    assert summary["production_teacher"] == "blocked_by_reference_ledger"
    assert summary["spatial_refinement"] is None
    photons = equal._read(dest / "base/falling/summary.json")["photons"]
    assert photons["absolute_imbalance_over_active"] == pytest.approx(0.0625)
    assert (
        abs(photons["residuals"]["transported"]["cumulative_signed_residual"]) < 1e-12
    )
    assert not photons["ledger"]["passed"]
    assert summary["source_history"]["falling"]["max_interval_shape_tv"] < 1e-12
    assert (
        len((dest / "base/rising/photons.csv").read_text().splitlines())
        == len(es.panel.EPOCHS) + 1
    )
    side = archive / "rt/rising/native_diagnostics/transport_diagnostics.jsonl"
    side.write_text(side.read_text().splitlines()[0] + "\n")
    with pytest.raises(ValueError, match="step count"):
        checks.run(original=archive, output=tmp_path / "bad", task="audit")


def test_parallel_case_order_and_refinements(archive, tmp_path):
    root = tmp_path / "checks"
    for i, task in enumerate(reversed(checks.TASKS)):
        checks.run(original=archive, output=root, task=task, upstream=tmp_path)
        status = equal._read(root / "summary.json")
        if not i:
            assert not status["requested_runs_complete"]
            assert status["subgrid_sensitivity"] is None
    assert status["requested_runs_complete"]
    assert status["reference_revision"] == "reference" and status["revision"] == "check"
    assert len(status["comparisons"]) == 7
    assert status["comparisons"]["24_vs_32_target24"]["common_dimension"] == 24
    assert status["comparisons"]["24_vs_32"]["common_dimension"] == 16
    assert status["comparisons"]["half_vs_quarter"]["fields"] == 2 * len(
        es.panel.EPOCHS
    )
    assert status["production_teacher"] == "blocked_by_reference_ledger"
    assert len(
        list(csv.DictReader((root / "dt_vs_half.csv").read_text().splitlines()))
    ) == 2 * len(es.panel.EPOCHS)
    assert equal._read(root / "clump2/falling/summary.json")["clumping_factor"] == 2
    for arm in checks.panel.ARMS:
        src = equal._read(root / f"base/{arm}/source_history.json")
        old = _decode(archive / f"rt/inputs/{arm}/input.bin")[-1]
        trial = _decode(root / f"rate/{arm}/input.bin")[-1]
        np.testing.assert_array_equal(old[0][-1], trial[0][-1])
        for j in range(1, len(old)):
            assert trial[j][0][0] * trial[j][-1].sum() == pytest.approx(
                src["steps"][j]["sfr_photons"], rel=2e-12
            )
        for k in (2, 4):
            stats = equal._read(root / f"time{k}/{arm}/summary.json")
            assert len(stats["history"]) == len(old)
            steps = _decode(root / f"time{k}/{arm}/input.bin")[-1]
            assert len(steps) == k * len(old)
            for j, ((dt, z, box), density, source) in enumerate(steps):
                orig = old[j // k]
                assert dt == orig[0][0] / k
                np.testing.assert_allclose(
                    density * box**3, orig[1] * orig[0][2] ** 3, rtol=1e-13
                )
                np.testing.assert_array_equal(source, orig[-1])
    with pytest.raises(FileExistsError):
        checks.run(original=archive, output=root, task="rate", upstream=tmp_path)


def test_refuse_mixed_archives_and_corruption(archive, tmp_path):
    with pytest.raises(ValueError, match="read-only"):
        checks.run(original=archive, output=archive / "overwrite", task="audit")
    root = tmp_path / "check"
    checks.run(original=archive, output=root, task="audit")
    with pytest.raises(ValueError, match="mix campaigns"):
        checks.run(original=archive, output=root, task="mesh16", upstream=tmp_path)
    with (archive / "rt/inputs/falling/input.bin").open("ab") as f:
        f.write(b"corrupt")
    with pytest.raises(ValueError, match="Changed file"):
        checks.run(original=archive, output=tmp_path / "retry", task="audit")
