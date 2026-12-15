"""Regression checks of mapping, physical estimators and synthetic figure generation."""

import csv
import json

import numpy as np
import pytest

from research.pc_transfer_emulator.photon_accounting import c2ray_es_compare as analysis
from research.pc_transfer_emulator.photon_accounting import c2ray_es_replay as es
from research.pc_transfer_emulator.photon_accounting.test_c2ray_es_replay import (
    _simulate,
)
from research.pc_transfer_emulator.photon_accounting.test_c2ray_es_rt import (
    archives as archives,  # noqa: PLC0414 - shared pytest fixtures
)
from research.pc_transfer_emulator.photon_accounting.test_c2ray_es_rt import (
    pilot as pilot,  # noqa: PLC0414 - shared pytest fixture
)
from research.pc_transfer_emulator.photon_accounting.test_c2ray_es_rt import (
    simulation as simulation,  # noqa: PLC0414 - shared pytest fixture
)


def test_mass_preserving_averages():
    x = np.zeros((4,) * 3)
    x[::2] = 1
    rho = 0.5 + x
    neutral, gas, product = analysis._coarsen(x, rho, 2)
    assert np.all(neutral == 0.5)
    assert np.all(gas == 1)
    assert np.all(product == 0.75)
    assert product.mean() == (x * rho).mean()
    assert analysis._clumping(gas) == 1
    assert analysis._clumping(np.zeros_like(x)) is None
    assert analysis._clumping(x) == 2
    with pytest.raises(ValueError, match="Invalid"):
        analysis._coarsen(x, -rho, 2)


def test_exact_and_interpolated():
    z = np.array([10, 8, 7])
    q = np.array([0.9, 0.4, 0.2])
    assert analysis.crossing(z, q, 0.4)["z"] == 8
    hit = analysis.crossing(z, q, 0.5)
    assert hit["z"] == pytest.approx(8.4)
    assert analysis._blend(q, hit) == pytest.approx(0.5)
    for v in ([0.5, 0.5, 0.2], [0.8, 0.2, 0.6], [0.9, 0.8, 0.6]):
        with pytest.raises(ValueError, match="crossings"):
            analysis.crossing(z, v, 0.5)


def test_shared_hydrogen_proxy_and_native_totrec():
    cosmo = analysis.inputs.template()[0]
    rho = np.ones((2, 4, 4, 4))
    x = rho * 0.5
    a = {
        "z": np.array([9.0, 8.0]),
        "capacity": rho,
        "xHI": x,
        "neutral": x * rho,
        "native_totrec": [3, 1],
        "native_recomions": [0, 1],
        "dt_seconds": [10, 5],
        "metadata": {"initial_total_nuclei": 10},
    }
    rt, _, _ = analysis._histories(a, "RT", "rising", cosmo)
    stock, signal, spectra = analysis._histories(a, "ES", "rising", cosmo)
    assert stock[0]["native_totrec"] is None
    assert rt[1]["native_cumulative_totrec_per_nucleus"] == pytest.approx(0.4)
    assert stock[0]["H_caseB_proxy_per_H_Gyr"] == rt[0]["H_caseB_proxy_per_H_Gyr"]
    assert stock[0]["H_caseB_proxy_per_H_Gyr"] == pytest.approx(0.39, abs=0.02)
    assert signal[0].mean() == pytest.approx(13.54, abs=0.1)
    assert np.allclose(spectra[0]["P_teacher"], 0)


@pytest.mark.parametrize("archives", [es.panel.EPOCHS], indirect=True)
def test_replay_to_matched_fields(archives, pilot, tmp_path, monkeypatch):
    _simulate(monkeypatch)
    root = tmp_path / "es"
    es.run(matched=archives, output=root)
    rt = analysis.load_rt(pilot)
    stock = analysis._load_es(root, pilot, rt)
    assert np.all(stock["rising"]["xHI"] == 0.25)
    assert stock["rising"]["slices"].shape == (48, 2, 32, 32)
    path = root / "falling/z20.npz"
    path.write_bytes(path.read_bytes() + b"changed")
    with pytest.raises(ValueError, match="Invalid replay receipt"):
        analysis._load_es(root, pilot, rt)


def test_synthetic_figures_and_power(tmp_path, monkeypatch):
    pytest.importorskip("matplotlib")
    # Sweep all three stages on small, explicitly synthetic fields.
    z = np.asarray(es.panel.EPOCHS)
    indices = np.indices((16, 16, 16))
    amp = np.sin(indices[0] * np.pi / 8) + np.cos(indices[1] * np.pi / 4)

    def fields(phase):
        contrast = np.roll(amp, phase, axis=0)
        x = np.clip(0.5 + (z[:, None, None, None] - 7.5) * 0.19 + contrast * 0.31, 0, 1)
        rho = np.broadcast_to(1 - amp * 0.15, x.shape)
        return {
            "xHI": x,
            "slices": np.repeat(
                np.repeat(np.stack([x[:, :, :, 8]] * 2, axis=1), 8, axis=-1), 8, axis=-2
            ),
            "capacity": rho,
            "neutral": x * rho,
            "z": z,
            "metadata": {
                "seed": 107031,
                "initial_total_nuclei": 100,
                "ledger_passed": False,
            },
            "native_totrec": np.ones(len(z)),
            "native_recomions": np.zeros(len(z)),
            "dt_seconds": np.ones(len(z)) * 1e15,
        }

    monkeypatch.setattr(
        analysis, "load_rt", lambda _: {"rising": fields(1), "falling": fields(2)}
    )
    monkeypatch.setattr(
        analysis, "_load_es", lambda *_: {"rising": fields(3), "falling": fields(4)}
    )
    for path in ("manifest.json", "pair.json"):
        (tmp_path / path).write_text("{}")
    out = tmp_path / "results"
    analysis.run(es=tmp_path, pilot=tmp_path, output=out, rays=256)
    assert (out / "comparison.pdf").read_bytes().startswith(b"%PDF")
    assert len(list(out.glob("*.png"))) == 11
    assert len(json.loads((out / "mfp.json").read_text())) == 108
    summary = json.loads((out / "summary.json").read_text())
    assert summary["complete"] and not summary["rt"]["falling"]["ledger_passed"]
    assert len(summary["matched"]) == 12
    with np.load(out / "matched_fields.npz") as maps:
        assert np.mean(maps["rising_RT_30_xHI"]) == pytest.approx(0.3)
    with (out / "power_matched.csv").open() as file:
        rows = list(csv.DictReader(file))
    assert len(rows) == 12 * 8
    assert sum(r["primary"] == "True" for r in rows) == 12 * 3
    assert any(
        abs(float(r["delta2_of_blended_map_mK2"]) - float(r["delta2_mK2"])) > 1e-4
        for r in rows
    )
