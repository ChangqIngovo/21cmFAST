"""Exercise the signed full-campaign decision independently of field-level pass flags."""

import numpy as np
import pytest

from . import island_distilled_gadi as g


def _campaign(output, monkeypatch, *, full=True, candidate=True):
    """Repeat an exact, nonconstant small-grid forecast over the registered plan."""
    monkeypatch.setitem(g.data.GEOMETRY, "dimension", 8)
    cfg = {"multi_epoch": full, "spatial": True, "continuous": candidate}
    g._save(output / "campaign.json", g.data.signed(cfg))
    methods = (*g.METHODS, "trajectory")
    if candidate:
        methods += ("continuous",)
    ident = {method: method + "-digest" for method in methods}
    (output / "scores").mkdir()
    c = np.ones((8, 8, 8))
    s = np.zeros_like(c)
    s[:3] = 0.8

    def predict(s, c):
        return 1 - s / c, {"predicted_unabsorbed": 0.0}

    x = predict(s, c)[0]
    inputs = s, c, x, x, 0.0, {}, {}
    template = g.score_case(
        next(g.cases(full)), dict.fromkeys(methods, predict), inputs
    )
    for case in g.cases(full):
        group, seed, _, z, _ = case
        row = {**template, "case": list(case), "identity": ident}
        for score in row["methods"].values():
            score["redshift"] = z
        if group != "historical":
            row["sources"] = {
                **template["sources"],
                "initial_density_sha256": str(seed),
            }
        g._save(output / "scores" / (g.case_id(case) + ".json"), g.data.signed(row))
    return ident


def test_full_signed_report_covers_histories_and_all_arms(tmp_path, monkeypatch):
    """Aggregate all registered arms, paths, epochs and baselines without reopening weights."""
    ident = _campaign(tmp_path, monkeypatch)
    report = g.report(tmp_path, ident, write=True)
    assert g.data.read_result(tmp_path / "summary.json") == report
    assert report["full_release_passed"]
    assert report["selected"] == "continuous"
    assert set(report["summary"]) == set(ident)
    coverage = report["validation_coverage"]
    assert coverage["cohorts"]["history"]["completed"] == 192
    assert coverage["cohorts"]["historical"]["completed"] == 6
    assert coverage["adjacent_steps"] == 188
    assert coverage["slope_pairs"] == 103
    assert coverage["distinct_initial_conditions"] == 6
    stats = report["summary"]["continuous"]
    assert stats["primary_spectra"]["measurable_passed"] == 206
    assert stats["mass_slope_passed"] == stats["volume_slope_passed"] == 103
    assert stats["monotone_passed"] == stats["contracting_passed"] == 206
    assert stats["reserve_passed"] == stats["endpoint_passed"] == 206
    assert stats["ledger_passed"] == stats["objects_passed"] == 206

    case = next(c for c in g.cases() if c[0] == "history")
    path = tmp_path / "scores" / (g.case_id(case) + ".json")
    row = g.data.read_result(path)
    row["sources"]["initial_density_sha256"] = "mixed"
    row["source_multipliers"].pop()
    row["methods"]["continuous"]["power"]["bins"].pop(0)
    g._save(path, g.data.signed(row))
    damaged = g.report(tmp_path, ident, write=False)
    assert damaged["complete"]
    assert damaged["all_scientific_gates_pass"]
    assert not damaged["full_release_passed"]
    checks = damaged["full_release_checks"]
    assert not checks["initial_conditions"]
    assert not checks["complete_source_sweep"]
    assert not checks["primary_spectra"]
    path.unlink()
    partial = g.report(tmp_path, ident, write=False)
    assert not partial["complete"]
    assert not partial["full_release_passed"]
    assert not partial["full_release_checks"]["all_adjacent_steps"]
    assert not partial["full_release_checks"]["all_slope_pairs"]


def test_quick_scope_and_legacy_scores_cannot_release_candidate(tmp_path, monkeypatch):
    """Do not relabel the previous model or mistake a late-time pilot for a release."""
    legacy = _campaign(tmp_path, monkeypatch, full=False, candidate=False)
    report = g.report(tmp_path, legacy, write=False)
    assert report["selected"] == "trajectory"
    assert report["all_scientific_gates_pass"]
    assert not report["full_release_passed"]
    assert not report["full_release_checks"]["full_scope"]
    cfg = g.data.read_result(tmp_path / "campaign.json")
    g._save(tmp_path / "campaign.json", g.data.signed({**cfg, "continuous": True}))
    with pytest.raises(ValueError, match="requires a continuous"):
        g.report(tmp_path, legacy, write=False)
    with pytest.raises(ValueError, match="another case or model"):
        g.report(tmp_path, {**legacy, "continuous": "candidate"}, write=False)


def test_candidate_gates_and_paired_mass_response(tmp_path, monkeypatch):
    """Count candidate failures while leaving both paired spatial baselines intact."""
    identity = _campaign(tmp_path, monkeypatch, full=False)
    case = next(c for c in g.cases(False) if c[2] == "rising")
    path = tmp_path / "scores" / (g.case_id(case) + ".json")
    row = g.data.read_result(path)
    candidate = row["methods"]["continuous"]
    candidate["mass_xhi"] *= 0.8
    candidate["gates"]["reserve"] = False
    candidate["response"].update({"monotone": False, "pass": False})
    g._save(path, g.data.signed(row))
    report = g.report(tmp_path, identity, write=False)
    assert not report["all_scientific_gates_pass"]
    assert report["failed_gates"]["trajectory"] == []
    assert report["summary"]["continuous"]["mass_slope_passed"] == 3
    assert report["summary"]["continuous"]["volume_slope_passed"] == 4
    assert report["summary"]["continuous"]["monotone_passed"] == 7
    bound = report["joint_power_bounds"][g.case_id(case)]["continuous"]
    assert bound["neutral_mass_ratio"] == pytest.approx(0.8)
    assert bound["optimal_raw_power_ratio"] == pytest.approx(2 * 0.64 / 1.64)
    assert bound["min_joint_fractional_error"] == pytest.approx(0.36 / 1.64)
    assert not bound["mass_compatible_with_power_tol"]


def test_primary_shells_at_endpoints_and_nonzero_references(monkeypatch):
    """An undefined normalized ratio cannot pass on a positive reference shell."""
    monkeypatch.setitem(g.data.GEOMETRY, "dimension", 8)
    c = np.ones((8, 8, 8))
    f = c.copy()
    f[:3] = 0.2

    def score(pred, truth):
        return {
            "power": g.scoring._power(pred, truth, c, 256.0),
            "reference_mass_xhi": float(truth.mean()),
            "mass_xhi": float(pred.mean()),
        }

    zero = score(c, c)
    endpoint = score(c * 0, c * 0)
    active = score(f, f)
    stats = g._primary_spectra([zero, endpoint])
    assert stats["zero_primary_power_fields"] == stats["ionized_endpoint_fields"] == 1
    assert not stats["pass"]
    assert not stats["measurable_passed"]
    assert g._joint_power_bound(endpoint) is g._joint_power_bound(zero) is None
    assert g._primary_spectra([active, zero, endpoint])["pass"]
    invalid = g._primary_spectra([score(c * 0, f)])
    assert not invalid["pass"]
    assert invalid["undefined_positive_reference_shells"] == 1
    first = active["power"]["bins"][0]
    first.update(signed_raw=0.05, signed_normalized=-0.05)
    assert g._primary_spectra([active])["pass"]
    first["signed_normalized"] = -0.050001
    assert not g._primary_spectra([active])["pass"]


def test_single_sweep_timings_and_shared_nominal():
    """Measure one cached sweep plus two standalone passes and reject nominal drift."""
    c = np.ones((8, 8, 8))
    s = np.zeros_like(c)
    s[:3] = 0.8
    calls = []

    def predict(s, c):
        calls.append("single")
        return 1 - s / c, {"predicted_unabsorbed": 0.0}

    def sweep(s, c, factors):
        calls.append(factors)
        for f in factors:
            yield 1 - s * f / c, {"predicted_unabsorbed": 0.0}

    case = next(g.cases())
    x = 1 - s / c
    inputs = s, c, x, x, 0.0, {}, {}
    row = g.score_case(case, {"continuous": g._ScaledPredictor(predict, sweep)}, inputs)
    assert calls == [g.FACTORS, "single", "single"]
    score = row["methods"]["continuous"]
    assert score["response"]["pass"]
    assert 0 <= score["cold_wall_seconds"] <= score["sweep_wall_seconds"]
    assert score["amortized_wall_seconds"] == score["sweep_wall_seconds"] / len(
        g.FACTORS
    )

    def changed(s, c, factors):
        for f, (field, audit) in zip(factors, sweep(s, c, factors), strict=True):
            yield field * (0.95 if f == 1 else 1.0), audit

    with pytest.raises(ArithmeticError, match="changed the prediction"):
        g.score_case(case, {"continuous": g._ScaledPredictor(predict, changed)}, inputs)


def test_held_out_initial_density_must_be_independent():
    """Exclude both the fit and spectral calibration labels from validation."""
    model = {
        "parent": {"training": {"cases": [{"ic": "parent"}]}},
        "spectral_initial_conditions": ["calibration"],
    }
    g._check_held_out(model, "independent")
    for ic in ("parent", "calibration", None):
        with pytest.raises(ValueError, match="held-out initial conditions"):
            g._check_held_out(model, ic)


def test_candidate_weights_are_bound_and_cannot_be_swapped(tmp_path, monkeypatch):
    """Exercise both real checkpoint loaders and the ordered zero-fluence path."""
    from . import island_distilled_emulator as cnn
    from . import island_latent_trajectory as api
    from . import island_learned_inventory as inventory

    monkeypatch.setattr(g.legacy, "load_bundle", lambda *a, **kw: {})
    monkeypatch.setattr(g.front, "attach", lambda *a: {"model_sha256": "test"})
    monkeypatch.setattr(inventory, "curve", lambda *a, **kw: (None, None, 0.0))
    cfg = {"spatial": True, "continuous": True}
    g._save(tmp_path / "campaign.json", g.data.signed(cfg))
    parent = cnn.package_model({}, {}, training={"cases": [{"ic": "fit"}]})
    cnn.save(tmp_path / "emulator.json", parent)
    baseline = {
        "schema": api.SCHEMA,
        "parent": parent,
        "stages": list(api.STAGES),
        "training_seeds": [],
        "readout": {},
    }
    trial = {
        **baseline,
        "continuous": True,
        "decoder": "ordered-dose-v1",
        "spectral_initial_conditions": ["calibration"],
    }
    legacy = {**baseline, "sha256": cnn._digest(baseline)}
    api.save(tmp_path / "trajectory.json", legacy)
    with pytest.raises(ValueError, match="requires a continuous"):
        g._models(tmp_path, tmp_path, tmp_path)
    api.save(tmp_path / "continuous.json", {**trial, "sha256": cnn._digest(trial)})
    _, _, identity = g._models(tmp_path, tmp_path, tmp_path)
    geo = {"redshift": 6.5, "box_len": 256.0, "periods": 8}
    case = next(g.cases(False))
    sources = {"initial_density_sha256": "test"}
    predictors = g._spatial_predictors(tmp_path, identity, geo, case, sources)
    c = np.ones((8, 8, 8))
    row = g.score_case(case, predictors, (0 * c, c, c, c, 0.0, {}, sources))
    assert "amortized_wall_seconds" in row["methods"]["continuous"]
    assert "amortized_wall_seconds" not in row["methods"]["trajectory"]
    api.save(tmp_path / "continuous.json", legacy)
    with pytest.raises(ValueError, match="changed during evaluation"):
        g._spatial_predictors(tmp_path, identity, geo, case, sources)
    with pytest.raises(ValueError, match="requested method"):
        g._models(tmp_path, tmp_path, tmp_path)
