"""Check native controls, signed forecasts, and reproducible scoring."""

import json

import numpy as np
import pytest

from . import island_distilled_score as benchmark


def test_native_forecast_receipt_is_independent_of_teacher_and_detects_replacement(
    tmp_path, monkeypatch
):
    """Freeze independently of reference transport and reject changed forecast arrays."""
    cases = {k: v for k, v in benchmark.CASES.items() if v[1] != "N16"}
    monkeypatch.setattr(benchmark, "CASES", cases)

    def predict(model, source, capacity, **geometry):
        field = np.full_like(source, 0.4)
        emitted, absorbed = source.sum(), np.sum(capacity * (1.0 - field))
        return field, {"predicted_unabsorbed": max(0.0, emitted - absorbed)}

    def no_transport(*args, **kwargs):
        raise AssertionError("Forecast attempted to access teacher transport")

    monkeypatch.setattr(benchmark.emulator, "predict", predict)
    monkeypatch.setattr(benchmark.teacher, "_solve_doses", no_transport)
    directory = benchmark._forecast(
        tmp_path, {"sha256": "locked", "field_name": "distilled"}
    )
    monkeypatch.setattr(benchmark.emulator, "predict", no_transport)
    assert (
        benchmark._forecast(tmp_path, {"sha256": "locked", "field_name": "distilled"})
        == directory
    )
    receipt = directory / "forecast.json"
    record = json.loads(receipt.read_text())
    assert record["files"].keys() == cases.keys()

    def reference(root, case, order, source, capacity):
        x, diag = predict({}, source, capacity)
        return x, diag["predicted_unabsorbed"], str(order)

    monkeypatch.setattr(benchmark, "_reference", reference)
    scored = benchmark._score(tmp_path, receipt)
    assert scored["response_passed"] == len(cases)
    assert scored["scale_diagnostics"]["fields"] == len(cases)
    assert all(row["mae"] == 0.0 for row in scored["fields"].values())
    assert all(row["pass"] for row in scored["paired_source_placement"].values())
    (directory / (next(iter(cases)) + ".npz")).write_bytes(b"changed")
    with pytest.raises(ValueError, match="Frozen forecast changed"):
        benchmark._score(tmp_path, receipt)


def test_frozen_receipt_cannot_drop_a_case(tmp_path):
    """Require each registered native input in the receipt."""
    p = tmp_path / "forecast.json"
    record = {"model_sha256": "frozen", "files": {}}
    p.write_text(
        json.dumps({**record, "checksum": benchmark.teacher._checksum(record)})
    )
    with pytest.raises(ValueError, match="Incomplete"):
        benchmark._score(tmp_path, p)


def test_new_panels_bind_yields_and_independent_native_inputs(tmp_path):
    """Require 8 independent controls and a disjoint above-unity paired-yield stress test."""
    assert len(benchmark.STRUCTURE_CASES) == 8
    assert len(benchmark.ENDPOINT_CASES) == 4
    assert {v[0] for v in benchmark.ENDPOINT_CASES.values()}.isdisjoint(
        {v[0] for v in benchmark.STRUCTURE_CASES.values()}
    )
    for panel in ("structure", "endpoints", "blind", "epochs", "confirmation"):
        for name, case in benchmark._cases(panel).items():
            s, c = benchmark._native(case)
            assert float(s.sum() / c.sum()) == pytest.approx(case[3])
            assert (
                benchmark._checkpoint(tmp_path, case, 384) == tmp_path / name / "d384"
            )
            signed = benchmark._identity(case, 1536, s, c)
            assert signed["yield_per_H"] == case[3]
            assert signed.get("directions", signed.get("q")) == 1536


def test_new_panel_forecast_receipts_remain_separate(tmp_path, monkeypatch):
    """Key predictions by both fitted weights and the set of independent inputs."""

    def equivariant(model, s, c, **geometry):
        return np.zeros_like(c), {"predicted_unabsorbed": 0.0}

    monkeypatch.setattr(benchmark.emulator, "predict", equivariant)
    model = {"sha256": "weights", "field_name": "distilled"}
    for panel in ("structure", "endpoints", "blind", "epochs", "confirmation"):
        root = benchmark._forecast(tmp_path, model, panel=panel)
        receipt = benchmark._receipt(root / "forecast.json")
        assert receipt["panel"] == panel
        assert root.parent.name == panel
