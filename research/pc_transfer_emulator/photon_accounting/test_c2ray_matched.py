"""Input physics and end-to-end IO checks for the paired native teacher."""

import csv
import json
import os
import struct
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from research.c2ray_teacher import build, runner
from research.pc_evolution.native_history import native_hubble
from research.pc_transfer_emulator.native_replay import replay
from research.pc_transfer_emulator.photon_accounting import c2ray_inputs as source
from research.pc_transfer_emulator.photon_accounting import c2ray_matched as teacher
from research.pc_transfer_emulator.photon_accounting import (
    island_validation_data as panel,
)


def _decode(path):
    with path.open("rb") as f:
        assert f.read(8) == b"C2RTHHE2"
        n, nt, ns, thermal = struct.unpack("<4i", f.read(16))
        assert thermal == 1
        initial = np.fromfile(f, "<f8", 8)
        positions = np.fromfile(f, "<i4", 3 * ns).reshape(ns, 3)

        def gas():
            return np.fromfile(f, "<f8", n**3).reshape((n,) * 3, order="F")

        initial_gas = gas()
        steps = [
            (np.fromfile(f, "<f8", 3), gas(), np.fromfile(f, "<f8", ns))
            for _ in range(nt)
        ]
        assert not f.read(1)
    return initial, positions, initial_gas, steps


def _history():
    s = np.zeros((3, 16, 16, 16), dtype=np.float32)
    s[:, 1, 2, 3] = [1, 0, 0]
    s[:, 4, 5, 6] = [0, 2, 3]
    c = np.ones_like(s[0])
    c[1, 2, 3] = 3.75
    c[5, 2, 1] = 0.19
    return source.History(
        np.array([20.0, 19.5, 19.0]), s, c, np.arange(1, 4) / 16**3, 19.0
    )


def test_moving_source_clock_units_and_fortran_axes(tmp_path):
    h = _history()
    path = tmp_path / "input.bin"
    m = source.prepare(h, path, mode="matched", box_len=32, substeps=2, clumping=2)
    initial, pos, gas, steps = _decode(path)
    np.testing.assert_array_equal(pos, [[2, 3, 4], [5, 6, 7]])
    assert initial[0] == 20.5 and initial[-1] == 2
    rho = 3 * (0.6766 * 3.2407e-18) ** 2 * 0.04897468161869667 / (8 * np.pi * 6.6743e-8)
    nuclei = rho * (1 - 0.24 + 0.24 / 4) / 1.67262192369e-24
    cell = nuclei * (2 * 3.08567758e24) ** 3
    np.testing.assert_allclose(
        gas, h.capacity.astype(float) * nuclei * 21.5**3, rtol=1e-14
    )
    assert len(steps) == 6
    for (dt, z, box), density, q in steps:
        assert np.all(q >= 0)
        np.testing.assert_allclose(
            density * (box / 16) ** 3, h.capacity.astype(float) * cell, rtol=1e-13
        )
        assert dt * q.sum() / cell == pytest.approx(0.5, rel=1e-13)
    assert steps[0][2][1] == 0 and steps[2][2][0] > 0 and steps[-1][2][0] == 0
    assert m["total_emitted_photons"] / cell == pytest.approx(3)
    assert [
        r["redshift_end"] for r in m["steps"] if r["endpoint"]
    ] == h.redshifts.tolist()
    with pytest.raises(FileExistsError):
        source.prepare(h, path, mode="matched", box_len=32)


def test_sfr_and_coeval_are_distinct(tmp_path):
    h = _history()
    c, t = source.template()
    m = source.prepare(h, tmp_path / "sfr", mode="sfr", box_len=32)
    assert len(m["steps"]) == 2
    q = _decode(tmp_path / "sfr")[-1][0][2]
    np.testing.assert_allclose(
        q / m["mean_native_cell_nuclei"],
        [native_hubble(20, c) / (2 * t), native_hubble(19.5, c) / t],
        rtol=1e-14,
        atol=0,
    )
    h = replace(
        h, redshifts=h.redshifts[-1:], sources=h.sources[-1:], targets=h.targets[-1:]
    )
    with pytest.raises(ValueError, match="exposure"):
        source.prepare(h, tmp_path / "missing", mode="coeval", box_len=32)
    for myr in (1, 3):
        m = source.prepare(
            h, tmp_path / str(myr), mode="coeval", box_len=32, exposure_myr=myr
        )
        (dt, z, _), _, q = _decode(tmp_path / str(myr))[-1][0]
        assert z == 19 and dt == myr * 31557600e6
        assert q[0] * dt / m["mean_native_cell_nuclei"] == pytest.approx(3)


def test_reject_invalid_targets_and_grids(tmp_path):
    h = _history()
    bad = replace(h, sources=h.sources[::-1], targets=h.targets[::-1])
    with pytest.raises(ValueError, match="Decreasing"):
        source.prepare(bad, tmp_path / "bad", mode="matched", box_len=32)
    with pytest.raises(ValueError, match="budget"):
        source.prepare(
            replace(h, targets=h.targets * 2),
            tmp_path / "bad",
            mode="matched",
            box_len=32,
        )
    with pytest.raises(ValueError, match="Invalid"):
        source.prepare(
            replace(h, capacity=h.capacity * 0),
            tmp_path / "bad",
            mode="matched",
            box_len=32,
        )
    assert not (tmp_path / "bad").exists()


@pytest.mark.parametrize("seed", panel.SEEDS)
def test_archived_global_budgets_on_synthetic_maps(tmp_path, seed):
    # Only the means and clocks are real. No Gadi field or RT result is implied.
    rows = source.audit_rows(seed)
    z = np.array(panel.EPOCHS)
    targets = np.array([float(rows[e, "original_flat"]["mean_source"]) for e in z])
    for arm in panel.ARMS:
        s = np.zeros((len(z), 16, 16, 16))
        means = np.array([float(rows[e, "matched_" + arm]["mean_source"]) for e in z])
        s[np.arange(len(z)), np.arange(len(z)) % 16, 1, 2] = means * 16**3
        h = source.History(z, s, np.ones_like(s[0]), targets, 8.0)
        m = source.prepare(h, tmp_path / arm, mode="matched", box_len=256)
        cumulative = (
            np.cumsum([r["emitted_photons"] for r in m["steps"]])
            / m["initial_total_nuclei"]
        )
        np.testing.assert_allclose(cumulative, targets, rtol=2e-14, atol=0)
        assert len(cumulative) == 48
        if seed == 107031 and arm == "falling":
            m = source.prepare(h, tmp_path / "sfr", mode="sfr", box_len=256)
            at65 = sum(
                r["emitted_photons"] for r in m["steps"] if r["redshift_end"] >= 6.5
            )
            assert at65 / m["initial_total_nuclei"] == pytest.approx(
                0.32711943071260485, rel=1e-12
            )


@pytest.fixture
def archives(tmp_path, monkeypatch, request):
    """Small matched-replay fixtures, retaining the real read_match checks."""
    root = tmp_path / "matched"
    epochs = getattr(request, "param", (20.0, 19.5, 19.0))
    monkeypatch.setattr(panel, "EPOCHS", epochs)
    monkeypatch.setitem(source.native.GEOMETRY, "dimension", 32)
    anchors = {}
    for j, z in enumerate(epochs):
        c = np.ones((32,) * 3)
        c[0, 0, 0] = 1.5 + j
        for i, arm in enumerate(panel.ARMS):
            s = np.zeros_like(c, dtype="<f4")
            s[4 + i * 2, 6, 10] = float(j + 1)
            fields = {"s": s, "c": c, "x": np.full_like(s, 0.25)}
            scenario = "fid_" + arm
            p = panel._folder(root, 107031, z, arm)
            p.mkdir(parents=True)
            np.savez(p / "native.npz", **fields)
            digest = replay.digest(p / "native.npz")
            identity = {
                "seed": 107031,
                "geometry": source.native.GEOMETRY,
                "native_template_sha256": replay.TEMPLATE_SHA,
                "astro_overrides": {
                    "F_ESC10_ACG": -1.22,
                    "ALPHA_ESC": (-0.5, 0.5)[i],
                    "POP2_ION": 5000.0,
                },
            }
            receipt = {
                "identity": identity,
                "initial_density_sha256": "ic",
                "archive_sha256": digest,
                "z": z,
                "array_sha256": replay.fingerprint(fields),
            }
            (p / "stock_receipt.json").write_text(json.dumps(receipt))
            match = {
                "scenario": scenario,
                "seed": 107031,
                "z": z,
                "reference": "fid_flat",
                "effective_pop2_ion": 5000.0,
                "initial_density_sha256": "ic",
                "stock_receipt_sha256": replay.digest(p / "stock_receipt.json"),
                "archive_sha256": digest,
                "target_archive_sha256": "flat",
                **source.native.measure_match(s, s, float(s.mean())),
            }
            (p / "match.json").write_text(json.dumps(match))
            anchors[z, "original_flat"] = {
                "native_sha256": "flat",
                "mean_source": float(s.mean()),
            }
            anchors[z, "matched_" + arm] = {
                "native_sha256": digest,
                "source_sha256": receipt["array_sha256"]["s"],
                "mean_source": float(s.mean()),
            }
    monkeypatch.setattr(source, "audit_rows", lambda _: anchors)
    return root


def test_archive_pair_and_changed_bytes(archives, tmp_path):
    pair, _ = source.load_pair(archives, 107031, 16, panel.EPOCHS, 19.0)
    assert pair["rising"].sources[1, 3, 3, 5] == 0.25
    assert pair["falling"].capacity[0, 0, 0] == 1 + 2.5 / 8
    output = tmp_path / "prepared"
    teacher.run(
        matched=archives,
        upstream=None,
        output=output,
        reference_z=19.0,
        prepare_only=True,
    )
    assert (output / "inputs/rising/input.bin").exists() and not (
        output / "summary.json"
    ).exists()
    with (panel._folder(archives, 107031, 19.0, "falling") / "native.npz").open(
        "ab"
    ) as f:
        f.write(b"x")
    with pytest.raises(ValueError, match="archive"):
        source.load_pair(archives, 107031, 16, panel.EPOCHS, 19.0)


def test_counters_and_missing_scales():
    row = {
        "nominal_emitted_photons": 100.0,
        "transported_emitted_photons": 100.0,
        "primary_absorptions": 60.0,
        "boundary_outflow_photons": 39.0,
        "lls_loss_photons": 1.0,
        "secondary_ionizations": 20.0,
    }
    obs = {"counter_integrity_passed": True, "steps": [row]}
    assert teacher._ledger(obs)["passed"]
    row["primary_absorptions"] -= 1
    assert not teacher._ledger(obs)["passed"]
    row["transported_emitted_photons"] = None
    with pytest.raises(ValueError, match="emission"):
        teacher._ledger(obs)


def test_paired_output_contract(archives, tmp_path, monkeypatch):
    """Stub native transport only. Exercise conversion, state validation and scoring."""

    def fake_launch(executable, binary, dest, workers):
        dest.mkdir()
        _, _, _, steps = _decode(binary)
        shape = (len(steps), 16, 16, 16)
        fields = {key: np.zeros(shape) for key in build.FIELD_NAMES}
        fields["temperature_K"].fill(100)
        meta, events = [], []
        elapsed = 0.0
        for j, ((dt, z, box), gas, q) in enumerate(steps):
            fields["density_total_cm3"][j] = gas
            fields["xHII"][j].fill((j + 1) / 7)
            fields["xHII"][j, 0, 1, 1] = fields["xHII"][j, -1, 1, 1] = 0.01
            elapsed += dt
            meta.append(
                {
                    "dt_seconds": dt,
                    "redshift_mid": z,
                    "proper_box_cm": box,
                    "emitted_photons": q.sum() * dt,
                    "time_seconds": elapsed,
                }
            )
            events.append(
                {
                    "nominal_emitted_photons": q.sum() * dt,
                    "transported_emitted_photons": q.sum() * dt,
                    "primary_absorptions": 0.98 * q.sum() * dt,
                    "boundary_outflow_photons": 0.0,
                    "lls_loss_photons": 0.0,
                }
            )
        (dest / "native_output.bin").write_bytes(b"mock")
        return {
            "dimension": 16,
            "fields": fields,
            "steps": meta,
            "transport_diagnostics": {
                "steps": events,
                "cumulative": {},
                "counter_integrity_passed": True,
            },
        }, {
            "physical_controls": {
                "blackbody_temperature_K": 50000.0,
                "clumping_factor": 1.0,
            }
        }

    monkeypatch.setattr(runner, "_build", lambda *_: None)
    monkeypatch.setattr(runner, "_launch", fake_launch)
    dest = tmp_path / "out"
    report = teacher.run(
        matched=archives, output=dest, upstream=tmp_path, reference_z=19.0, substeps=2
    )
    assert (
        report["complete"]
        and not report["training_certified"]
        and not report["ledger_passed"]
    )
    assert report["epochs"] == 3
    for arm in panel.ARMS:
        with np.load(
            dest / "inputs" / arm / "source.npz", allow_pickle=False
        ) as features:
            assert set(features.files) == {"s", "c", "redshifts", "budget_target_mean"}
            assert features["s"].shape == (3, 16, 16, 16)
        with np.load(dest / arm / "xHI.npz", allow_pickle=False) as x:
            assert x["xHI"].shape == (3, 16, 16, 16)
            assert x["xHI"][0, 1, 1, 1] == pytest.approx(5 / 7)
    with (dest / "response.csv").open() as f:
        result = list(csv.DictReader(f))
    assert len(result) == 3 and float(result[0]["volume_response_pp"]) == 0
    assert (
        result[0]["falling_islands"] == "1" and result[0]["rising_neutral_grids"] == "2"
    )
    matched = json.loads((dest / "matched_power.json").read_text())
    assert matched["crossings"][0]["rising_over_falling"] is None
    assert matched["crossings"][2]["falling"]["status"] == "interpolated"
    with pytest.raises(ValueError, match="clumping_factor"):
        teacher.run(
            matched=archives,
            output=tmp_path / "bad-controls",
            upstream=tmp_path,
            reference_z=19.0,
            clumping=2.0,
        )
    assert not (tmp_path / "bad-controls/summary.json").exists()


@pytest.mark.skipif(
    not os.getenv("C2RAY_TEST_UPSTREAM"),
    reason="Set C2RAY_TEST_UPSTREAM for actual MPI transport",
)
def test_native_paired_smoke(archives, tmp_path):
    report = teacher.run(
        matched=archives,
        upstream=Path(os.environ["C2RAY_TEST_UPSTREAM"]),
        output=tmp_path / "native",
        workers=1,
        mode="coeval",
        redshift=19.0,
        exposure_myr=1.0,
    )
    assert report["complete"] and not report["training_certified"]
    for arm in panel.ARMS:
        assert report["arms"][arm]["transport_totals"]["primary_absorptions"] > 0


def test_dense_transport_input_readback(tmp_path):
    """Exercise dense emitters at both time resolutions with archived means."""
    rng = np.random.default_rng(20261215)
    z = np.array(panel.EPOCHS)
    for seed in panel.SEEDS:
        audit = source.audit_rows(seed)
        target = np.array([float(audit[e, "original_flat"]["mean_source"]) for e in z])
        c = source._reduce(np.exp(0.5 * rng.standard_normal((128,) * 3)), 16)
        for arm in panel.ARMS:
            means = [float(audit[e, "matched_" + arm]["mean_source"]) for e in z]
            width = 0.7 if arm == "falling" else 1.3
            s = np.exp(width * rng.standard_normal((len(z), 16, 16, 16)))
            s *= (means / s.mean(axis=(1, 2, 3)))[:, None, None, None]
            h = source.History(z, s, c, target, 8.0)
            for sub in (1, 2):
                p = tmp_path / f"{seed}_{arm}_{sub}"
                m = source.prepare(h, p, mode="matched", box_len=256.0, substeps=sub)
                _, pos, _, steps = _decode(p)
                assert len(pos) == 16**3 and len(steps) == 48 * sub
                atoms = m["mean_native_cell_nuclei"]
                cumulative = 0.0
                for i, ((dt, _, box), d, q) in enumerate(steps):
                    assert np.max(abs(d * (box / 16) ** 3 / (c * atoms) - 1)) < 2e-14
                    cumulative += dt * q.sum()
                    if (i + 1) % sub == 0:
                        assert (
                            abs(cumulative / (target[i // sub] * atoms * 16**3) - 1)
                            < 2e-14
                        )
