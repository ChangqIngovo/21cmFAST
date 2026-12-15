"""Exercise matched coeval regeneration with only the native solver stubbed."""

import json

import numpy as np
import pytest

from research.pc_transfer_emulator.photon_accounting import c2ray_es_replay as es
from research.pc_transfer_emulator.photon_accounting.test_c2ray_matched import (
    archives as archives,  # noqa: PLC0414 - shared pytest fixture
)


def _simulate(monkeypatch, corrupt=None):
    calls = []

    def fake(seed, n, hires, box, epochs, stage, *, astro_overrides):
        assert not stage.exists()
        assert (seed, n, hires, box) == (107031, 32, 384, 256)
        (z,) = epochs
        alpha = astro_overrides["ALPHA_ESC"]
        calls.append((z, alpha, astro_overrides["POP2_ION"]))
        stage.mkdir()
        j = es.panel.EPOCHS.index(z)
        gas = np.ones((n, n, n))
        gas[0, 0, 0] = 1.5 + j
        inventory = np.zeros_like(gas, dtype="<f4")
        inventory[4 if alpha < 0 else 6, 6, 10] = j + 1
        fields = {"x": np.full_like(inventory, 0.25), "s": inventory, "c": gas}
        if corrupt in fields:
            fields[corrupt][1, 1, 1] += 0.01
        run = {
            "identity": {
                "seed": seed,
                "geometry": es.native.GEOMETRY,
                "native_template_sha256": es.replay.TEMPLATE_SHA,
                "astro_overrides": astro_overrides,
            },
            "initial_density_sha256": "other" if corrupt == "ic" else "ic",
        }
        (stage / "native_run.json").write_text(json.dumps(run))
        path = stage / f"z{z:g}.npz"
        np.savez(path, **fields)
        receipt = {
            **run,
            "z": z,
            "archive_sha256": es.replay.digest(path),
            "array_sha256": es.replay.fingerprint(fields),
        }
        path.with_suffix(".json").write_text(json.dumps(receipt))

    monkeypatch.setattr(es.replay, "replay", fake)
    return calls


@pytest.mark.parametrize("archives", [es.panel.EPOCHS], indirect=True)
def test_native_replay_all_arms_and_yields(archives, monkeypatch, tmp_path):
    # Make one effective yield different from the template in the stub archive.
    folder = es.panel._folder(archives, 107031, 8.0, "rising")
    receipt = folder / "stock_receipt.json"
    info = json.loads(receipt.read_text())
    info["identity"]["astro_overrides"]["POP2_ION"] = 2500.0
    receipt.write_text(json.dumps(info))
    match = folder / "match.json"
    record = json.loads(match.read_text())
    record["stock_receipt_sha256"] = es.replay.digest(receipt)
    record["effective_pop2_ion"] = 2500.0
    record["budget_original_mean"] *= 2
    record["yield_factor"] = 0.5
    match.write_text(json.dumps(record))
    out = tmp_path / "es"
    calls = _simulate(monkeypatch)
    manifest = es.run(matched=archives, output=out)
    assert json.loads((out / "manifest.json").read_text()) == manifest
    assert manifest["complete"] and manifest["astro_options"]["RECOMB_MODEL"] == "none"
    assert len(calls) == 96
    assert calls == [
        (z, a, 2500.0 if (z, a) == (8, 0.5) else 5000.0)
        for z in es.panel.EPOCHS
        for a in (-0.5, 0.5)
    ]
    _, pilot_inputs = es.inputs.load_pair(archives, 107031, 16, es.panel.EPOCHS, 8.0)
    assert manifest["inputs"] == pilot_inputs
    for i, z in enumerate(es.panel.EPOCHS):
        for arm in es.panel.ARMS:
            path = out / arm / f"z{z:g}.npz"
            assert (
                es.replay.digest(path)
                == manifest["snapshots"][i][arm]["archive_sha256"]
            )
            with np.load(path, allow_pickle=False) as data:
                assert data["c"][0, 0, 0] == 1.5 + i
    with pytest.raises(FileExistsError):
        es.run(matched=archives, output=out)


@pytest.mark.parametrize("change", ["ic", "x", "c", "s"])
def test_reject_replay_drift(archives, monkeypatch, tmp_path, change):
    _simulate(monkeypatch, change)
    with pytest.raises(ValueError, match="changed|differs"):
        es.run(matched=archives, output=tmp_path / "new")
    assert not (tmp_path / "new/manifest.json").exists()


def test_protect_archive_and_allocation(archives, monkeypatch, tmp_path):
    monkeypatch.setenv("PBS_NCPUS", "4")
    with pytest.raises(ValueError, match="worker"):
        es.run(matched=archives, output=tmp_path / "new", workers=5)
    with pytest.raises(ValueError, match="archive"):
        es.run(matched=archives, output=archives / "new")
