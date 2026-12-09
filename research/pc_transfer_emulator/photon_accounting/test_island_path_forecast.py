"""Verify source-centred path geometry, cached extrapolation and pinned model provenance."""

import json

import numpy as np
import pytest

from . import island_monotone_surrogate as mono
from . import island_path_forecast as serving
from . import island_transport_surrogate as transport
from . import island_v3_gadi_data as data
from . import island_v3_pilot as parent
from .final_teacher_check import _checksum


def test_paths_match_explicit_copies_and_cache_by_length():
    """Folded paths must match the central cells of explicitly tiled odd and even domains."""
    rng = np.random.default_rng(338942)
    c = rng.uniform(0.4, 1.2, (3, 3, 3))
    s = np.zeros_like(c)
    s[0, 1, 1] = 0.93 * c.sum()
    counts = []
    for periods in (1, 2, 3):
        short = transport.transport_features(s, c, directions=96, periods=periods)
        slab = np.tile(s, (periods,) * 3)
        gas = np.tile(c, (periods,) * 3)
        tiled = transport.transport_features(slab, gas, directions=96, periods=1)
        np.testing.assert_allclose(tiled["xhi"][:3, :3, :3], short["xhi"], atol=3e-12)
        assert short["escape_per_H"] == pytest.approx(tiled["escape_per_H"], abs=3e-12)
        counts.append(short["escape_per_H"])
    assert counts[0] > counts[1] > counts[2]
    for bad in (0, -1, 1.5, True, 25):
        with pytest.raises(ValueError, match="box lengths"):
            transport.transport_features(s, c, periods=bad)
    np.testing.assert_array_equal(
        transport.transport_features(s, c, directions=96)["xhi"],
        transport.transport_features(s, c, directions=96, periods=8)["xhi"],
    )


def test_prepared_horizon_extends_same_path_and_phase(monkeypatch):
    """Both kinds of horizon growth retain the original path and finite-dose choice."""
    rng = np.random.default_rng(8115)
    c = rng.uniform(0.6, 1.4, (8,) * 3)
    s = rng.poisson(0.25, c.shape).astype(float)
    s *= 0.87 * c.sum() / s.sum()
    label = transport.transport_features(s, c, directions=96)["xhi"]
    model = mono.fit(
        [(5, s, c, None, None, label, label)],
        training_seeds=[5],
        directions=96,
        box_len=16.0,
    )
    kwargs = {"periods": 12, "phase_mode": "finite_pulse", "box_len": 16.0}
    cached = mono.prepare(model, s, c, **kwargs)
    real = mono.prepare
    calls = []

    def observed(*args, **kw):
        calls.append((kw["periods"], kw["phase_mode"]))
        return real(*args, **kw)

    monkeypatch.setattr(mono, "prepare", observed)
    extended, _ = mono.from_prepared(cached, 1.15)
    assert set(calls) == {(12, "finite_pulse")}
    direct, _ = mono.predict(model, 1.15 * s, c, **kwargs)
    np.testing.assert_allclose(extended, direct, atol=2e-12)
    calls.clear()
    limited = {**cached, "curve": cached["curve"].copy()}
    limited["curve"][-2] = 0.0
    mono.from_prepared(limited)
    assert set(calls) == {(12, "finite_pulse")}


def test_parent_sources_and_explicit_unselected_gadi_fit(tmp_path, monkeypatch):
    """A signed, independent fit must agree with the selection provenance."""
    source = parent._sources()
    monkeypatch.setattr(serving, "PARENT_SOURCE_SHA256", _checksum(source))
    model = {"schema": mono.SCHEMA, "angles": 1536, "readout": [1, 2]}
    mono_name = "monotone_surrogate"
    path = tmp_path / "selection.json"
    record = {
        "schema": "island-fluence-v3-gadi",
        "selected": "transport_surrogate",
        "model": {"schema": "other"},
        "source_sha256": source,
        "commit": "run-id",
    }
    path.write_text(json.dumps(data.signed(record)))
    fit = {
        "candidate": mono_name,
        "commit": "run-id",
        "fit_error": None,
        "model": model,
    }
    receipt = path.with_name("fit_monotone_surrogate.json")
    receipt.write_text(json.dumps(data.signed(fit)))
    with pytest.raises(ValueError, match="supports monotone"):
        serving.load_bundle(path)
    m = serving.load_bundle(
        path, candidate=mono_name, expected_model_sha256=_checksum(model)
    )
    assert m["parent_selected"] == "transport_surrogate"
    assert not m["using_selected_coefficients"]
    assert m["model"] == model
    receipt.write_text(json.dumps(data.signed({**fit, "commit": "unrelated"})))
    with pytest.raises(ValueError, match="independent"):
        serving.load_bundle(path, candidate=mono_name)
    modified = {**source, "rt.py": "000"}
    path.write_text(json.dumps(data.signed({**record, "source_sha256": modified})))
    with pytest.raises(ValueError, match="manifest"):
        serving.load_bundle(path, candidate=mono_name)


def test_regenerated_pilot_requires_explicit_coefficient_pin(tmp_path, monkeypatch):
    """A separately identified c2 fit must match the original training sets and spacing."""
    source = parent._sources()
    monkeypatch.setattr(serving, "PARENT_SOURCE_SHA256", _checksum(source))
    path = tmp_path / "forecast.json"
    model = {
        "schema": mono.SCHEMA,
        "angles": 1536,
        "training_seeds": list(parent.data.TRAIN),
        "shape": [16] * 3,
        "box_len": 32.0,
        "redshift": 6.5,
    }
    record = {
        "schema": "island-fluence-v3",
        "name": "monotone_surrogate",
        "source_sha256": source,
        "model": model,
    }
    path.write_text(json.dumps({**record, "sha256": _checksum(record)}))
    with pytest.raises(ValueError, match="independent coefficient pin"):
        serving.load_bundle(path)
    local = serving.load_bundle(path, expected_model_sha256=_checksum(model))
    assert local["parent_coefficient_origin"] == "regenerated_pilot"
    modified = {**record, "model": {**model, "training_seeds": list(parent.data.BLIND)}}
    path.write_text(json.dumps({**modified, "sha256": _checksum(modified)}))
    with pytest.raises(ValueError, match="training configuration"):
        serving.load_bundle(path, expected_model_sha256=_checksum(modified["model"]))


def test_extended_diagnostics_load_archived_sources(monkeypatch):
    """Read actual extended-source bytes and reject unrecognized future revisions."""
    actual = parent._sources()
    archived = {
        "island_score.py": "144091302a176db0b579584e3ae5c92816368e2788f42368cb9ff5b2f2d99323",
        "final_teacher_check.py": "3a98770ad25523c256a5af9fdf0d9e485aa4b07656a3c3e9e84035402bfe252c",
        "rt.py": actual["rt.py"],
    }
    monkeypatch.setattr(serving, "PARENT_SOURCE_SHA256", _checksum(archived))
    assert serving.compatible_parent_sources(archived) == {
        n: actual[n] for n in archived
    }
    for n in archived:
        monkeypatch.setattr(
            parent, "_sources", lambda n=n: {**actual, n: "unknown revision"}
        )
        with pytest.raises(ValueError, match="dependency"):
            serving.compatible_parent_sources(archived)
