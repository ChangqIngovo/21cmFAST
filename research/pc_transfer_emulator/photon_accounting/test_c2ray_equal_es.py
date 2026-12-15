"""Exercise native-grid calibration with only stock replay replaced."""

import json

import numpy as np
import pytest

from research.pc_transfer_emulator.photon_accounting import c2ray_equal_es as es


def _stub(monkeypatch, drift=None):
    calls = []

    def replay(seed, n, hires, box, epochs, output, *, astro_overrides):
        assert (seed, hires, box) == (107031, 384, 256)
        assert not output.exists()
        output.mkdir(parents=True)
        alpha = astro_overrides["ALPHA_ESC"]
        calibrated = "POP2_ION" in astro_overrides
        calls.append((n, alpha, tuple(epochs), calibrated))
        run = {
            "identity": {
                "geometry": dict(es.native.GEOMETRY, dimension=n),
                "seed": seed,
                "native_template_sha256": es.replay.TEMPLATE_SHA,
                "native_runtime": "stock",
                "astro_overrides": astro_overrides,
            },
            "initial_density_sha256": "other" if calibrated and drift == "ic" else "ic",
        }
        (output / "native_run.json").write_text(json.dumps(run))
        for z in epochs:
            i = es.panel.EPOCHS.index(z)
            density = np.ones((n,) * 3)
            density[0, 0, 0] += i * 0.01
            if drift == "density" and alpha < 0:
                density[1, 0, 0] += 0.5
            if drift == "replay" and calibrated:
                density[1, 0, 0] += 0.5
            budget = (i + 1) / 32
            if drift == "clock" and i:
                budget = 0.01
            factor = astro_overrides.get("POP2_ION", 5000) / 5000
            s = np.full_like(density, (1 + alpha) * factor * budget, dtype="<f4")
            s[0, 0, 0] *= 1 + alpha
            s[1, 0, 0] *= 1 - alpha
            if drift == "shape" and calibrated:
                s = s[::-1].copy()
            grids = {"s": s, "c": density, "x": np.clip(1 - s, 0, 1)}
            path = output / f"z{z:g}.npz"
            np.savez(path, **grids)
            receipt = dict(
                run,
                z=z,
                archive_sha256=es.replay.digest(path),
                array_sha256=es.replay.fingerprint(grids),
            )
            path.with_suffix(".json").write_text(json.dumps(receipt))

    monkeypatch.setattr(es.replay, "replay", replay)
    return calls


def test_equal_native_grid_and_fresh_yields(tmp_path, monkeypatch):
    calls = _stub(monkeypatch)
    out = tmp_path / "es"
    report = es.run(output=out, workers=1)
    assert json.loads((out / "manifest.json").read_text()) == report
    assert report["complete"] and report["ic_sha256"] == "ic"
    assert report["geometry"] == dict(es.native.GEOMETRY, dimension=24)
    assert len(calls) == 3 + 96
    assert calls[:3] == [(24, a, es.panel.EPOCHS, False) for a in (0, -0.5, 0.5)]
    for i, z in enumerate(es.panel.EPOCHS):
        assert report["targets"][i] == (i + 1) / 32
        for arm, slope in zip(es.panel.ARMS, (-0.5, 0.5), strict=True):
            record = report["snapshots"][i][arm]
            path = out / arm / f"z{z:g}.npz"
            assert record == json.loads(path.with_suffix(".json").read_text())
            assert record["archive_sha256"] == es.replay.digest(path)
            params = record["identity"]["astro_overrides"]
            assert params["POP2_ION"] == pytest.approx(5000 / (1 + slope))
            with np.load(path, allow_pickle=False) as f:
                assert f["x"].shape == (24, 24, 24)
                assert f["s"].mean() == report["targets"][i]
                assert f["c"][0, 0, 0] == 1 + i * 0.01
    with pytest.raises(FileExistsError):
        es.run(output=out, workers=1)


@pytest.mark.parametrize(
    "drift,error",
    [
        ("ic", "initial conditions"),
        ("density", "density"),
        ("replay", "Density"),
        ("shape", "source_shape_relative_l1"),
        ("clock", "budget decreased"),
    ],
)
def test_reject_drift(tmp_path, monkeypatch, drift, error):
    monkeypatch.setattr(es.panel, "EPOCHS", (20.0, 8.0))
    _stub(monkeypatch, drift)
    with pytest.raises(ValueError, match=error):
        es.run(output=tmp_path / "es", dimension=16, workers=1)
    assert not (tmp_path / "es" / "manifest.json").exists()


def test_refuse_wrong_grid_or_allocation(tmp_path, monkeypatch):
    monkeypatch.setenv("PBS_NCPUS", "4")
    with pytest.raises(ValueError, match="dimension"):
        es.run(output=tmp_path, dimension=128, workers=1)
    with pytest.raises(ValueError, match="worker"):
        es.run(output=tmp_path, dimension=32, workers=8)
