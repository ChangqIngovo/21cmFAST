"""Gadi coverage, checkpoint integrity and validation isolation for the V3 model."""

import json
from types import SimpleNamespace

import numpy as np
import pytest

from . import island_v3_gadi as gadi
from . import island_v3_gadi_data as data
from . import island_v3_gadi_score as score


def test_registration_and_cost():
    """A 48-epoch one-seed benchmark contains 192 high/low transports beyond late calibration."""
    seed = data.HISTORY_SEEDS[0]
    late = gadi._plan("late", (seed,))
    full = gadi._plan("history", (seed,))
    assert [t for group in late for t in group if t[0] == "controlled"] == [
        ("controlled", a) for a in score.epochs.ARMS
    ]
    assert len(late[0]) == 12
    assert {t[1] for t in late[0]} == set(data.DEVELOPMENT)
    assert all(t[-1] == 1536 for t in late[0])
    stages = full[len(late) :]
    assert [len(x) for x in stages] == [3, 192, 48]
    assert {t[2] for t in stages[1]} == set(data.EPOCHS)
    assert len(data.EPOCHS) == 48
    assert data.EPOCHS[0] == 20
    assert data.EPOCHS[-1] == 3
    assert not set(data.HISTORY_SEEDS) & {*data.DEVELOPMENT, *data.SPLITS["blind"]}
    assert [len(p) for p in gadi._plan("anchors", (seed,))][-2:] == [24, 6]
    assert [len(p) for p in gadi._plan("screen", data.HISTORY_SEEDS)][-2:] == [6, 96]


def test_signed_reference_and_zero(tmp_path, monkeypatch):
    """A new folded worker and its reader agree and detect changed provenance."""
    s = np.zeros((4,) * 3)
    c = np.ones_like(s)
    case = (data.HISTORY_SEEDS[0], 6.5, "falling", 384)
    work = tmp_path / "commit"
    monkeypatch.setattr(
        data, "inputs", lambda *args: ({"s": s, "c": c}, "native", "ic")
    )
    data.transport(tmp_path, work, *case, 2)
    field, reserve = data.reference(
        tmp_path, work, *case, {"s": s, "c": c}, "native", "ic"
    )
    np.testing.assert_array_equal(field, c)
    assert reserve == 0
    with pytest.raises(ValueError, match="different inputs"):
        data.reference(tmp_path, work, *case, {"s": s, "c": c}, "changed", "ic")
    # A nonzero native source exercises a genuine compiled 32-dose folded solve.
    s[1, 1, 1] = 1.1
    case = (*case[:2], "rising", 384)
    data.transport(tmp_path, work, *case, 2)
    field, reserve = data.reference(
        tmp_path, work, *case, {"s": s, "c": c}, "native", "ic"
    )
    assert field.min() < 0.5
    assert abs(s.sum() - np.sum((1 - field) * c) - reserve) < 1e-12
    checkpoint = work / data.reference_case(*case) / "checkpoint.npz"
    with np.load(checkpoint) as cp:
        x = cp["ions"]
        state = str(cp["state"])
    x.flat[0] = 0.8
    np.savez(checkpoint, ions=x, state=state)
    with pytest.raises(ValueError, match="inconsistent"):
        data.reference(tmp_path, work, *case, {"s": s, "c": c}, "native", "ic")


def test_summary_requires_full_references(tmp_path):
    """Completing every cheap forecast or six anchors cannot pass all-redshift certification."""
    seed = data.HISTORY_SEEDS[0]

    selection = {"selected": "fixture"}
    stamp = data.teacher._checksum(selection)
    (tmp_path / "selection.json").write_text(json.dumps(data.signed(selection)))
    (tmp_path / "focus_107097_rising.json").write_text(
        json.dumps(
            data.signed(
                {
                    "selection_sha256": stamp,
                    "seed": 107097,
                    "z": 6.5,
                    "slope": "rising",
                    "regions": {},
                    "score": {"scientific_pass": True, "gates": {"grid": True}},
                }
            )
        )
    )

    def put(op, s, z, success=True):
        side = {
            "selection_sha256": stamp,
            "prediction_seconds": 1.0,
            "model_supported": True,
            "response": {"pass": True},
        }
        if op == "score":
            side.update(reference={}, score={"scientific_pass": success})
            if z == data.LATE:
                side["runtime"] = {"selected_over_incumbent": 0.5}
        row = {
            "seed": s,
            "z": z,
            "scope": op,
            "arms": dict.fromkeys(data.ARMS, side),
            "slopes": {"within_one_pp": op == "score"},
        }
        from research.pc_transfer_emulator.validated.run import write

        write(gadi._receipt(tmp_path, (op, s, z)), data.signed(row))

    for s in data.SPLITS["blind"]:
        put("score", s, data.LATE)
    for z in data.EPOCHS:
        put("screen", seed, z)
    cheap = gadi._summary(tmp_path, "screen", (seed,))
    assert cheap["execution_complete"]
    assert not cheap["full_certification_passed"]
    assert cheap["prospective_paired_reference_epochs"] == 0
    for z in data.ANCHORS:
        put("score", seed, z)
    anchors = gadi._summary(tmp_path, "anchors", (seed,))
    assert anchors["execution_complete"]
    assert not anchors["full_certification_passed"]
    incomplete = gadi._summary(tmp_path, "history", (seed,))
    assert not incomplete["execution_complete"]
    for z in data.EPOCHS:
        put("score", seed, z)
    assert gadi._summary(tmp_path, "history", (seed,))["full_certification_passed"]
    path = gadi._receipt(tmp_path, ("score", seed, data.LATE))
    late = data.read_result(path)
    late["arms"]["rising"].pop("runtime")
    path.write_text(json.dumps(data.signed(late)))
    assert not gadi._summary(tmp_path, "history", (seed,))["full_certification_passed"]
    late["arms"].pop("falling")
    path.write_text(json.dumps(data.signed(late)))
    with pytest.raises(ValueError, match="unpaired"):
        gadi._summary(tmp_path, "history", (seed,))
    put("score", seed, data.LATE)
    put("score", seed, 3.0, False)
    assert not gadi._summary(tmp_path, "history", (seed,))["full_certification_passed"]


def test_rolling_scheduler_is_bounded_and_reattaches(tmp_path, monkeypatch):
    """Resuming a stage with a live job never submits it twice."""
    jobs = []

    def submit(argv, **kwargs):
        assert argv[0] == "qsub"
        jobs.append(kwargs["env"]["PCV3_TASK"])
        return SimpleNamespace(returncode=0, stdout=f"{len(jobs)}.gadi", stderr="")

    monkeypatch.setattr(gadi.subprocess, "check_output", lambda *a, **kw: "script")
    monkeypatch.setattr(gadi, "_pbs", submit)
    monkeypatch.setattr(gadi, "current_job", lambda attempt: attempt.get("job_id"))
    (tmp_path / "campaign.json").write_text(json.dumps({"parent": str(tmp_path)}))
    phases = gadi._plan("late", data.HISTORY_SEEDS[:1])[:1]
    assert not gadi._tick(tmp_path, tmp_path, tmp_path, phases, 1)
    assert len(jobs) == 1
    assert not gadi._tick(tmp_path, tmp_path, tmp_path, phases, 1)
    assert len(jobs) == 1


def test_unseen_redshift_not_silently_relabelled(tmp_path, monkeypatch):
    """A model restricted to its training epoch records its unsupported prediction."""
    from research.pc_transfer_emulator.validated.run import write

    write(
        tmp_path / "selection.json",
        data.signed({"selected": "a", "model": {}, "reserved_original_ics": ["old"]}),
    )
    c = np.ones((2,) * 3)
    monkeypatch.setattr(data, "inputs", lambda *a: ({"s": c, "c": c}, "foo", "new"))

    def fail(name, model, s, capacity, z, threads):
        assert z == 7
        raise ValueError("unsupported redshift")

    monkeypatch.setattr(score, "_run", fail)
    _, x, a, row = score._forecast(
        tmp_path, tmp_path, data.HISTORY_SEEDS[0], 7.0, "rising", 2
    )
    assert x is a is None
    assert row["model_supported"] is False


def test_choice_locked_on_registered_development(tmp_path, monkeypatch):
    """Calibrate on four seeds and select using both arms of the two validation ICs."""
    from . import island_context_model, island_study_report

    calls = []
    s = np.ones((2,) * 3, dtype=float)

    def example(study, work, seed, z, arm, threads, *, with_prior=True):
        calls.append((seed, arm))
        assert seed not in data.SPLITS["blind"]
        return (seed, s, s, s, 0.0, s, s), 0.0, "native", str(seed)

    monkeypatch.setattr(score, "audit_prospective_splits", lambda *a, **kw: {})
    monkeypatch.setattr(score, "_example", example)
    monkeypatch.setattr(
        score.v3,
        "fit_family",
        lambda samples, **kw: {
            kw["names"][0]: {"n": len(samples), "traces": len(kw["extra_exposures"])}
        },
    )
    monkeypatch.setattr(
        score, "_run", lambda *a: (s, {"relative_photon_residual": 0.0})
    )
    monkeypatch.setattr(score.v3, "assess", lambda *a: {"scientific_pass": True})
    monkeypatch.setattr(score.v3, "response_check", lambda *a, **kw: {"pass": True})
    chooser = []

    def select(rows, transfer_rows=None):
        chooser.append((rows, transfer_rows))
        return "model"

    monkeypatch.setattr(score.v3, "choose_validation", select)
    monkeypatch.setattr(score, "_previous", lambda *args: (s, {}))

    def predictor(name, model, x, c, *, redshift, box_len, threads):
        assert (box_len == 256.0 and redshift == data.LATE) or (
            box_len == score.epochs.BOX and redshift in dict(score.epochs.EPOCHS)
        )
        return x, {"relative_photon_residual": 0.0}

    monkeypatch.setattr(score.v3, "predict_native", predictor)
    prepared = []

    def prep(path, z, arm, threads, *, seed):
        assert seed == score.epochs.DEVELOPMENT_SEED != score.epochs.SEED
        prepared.append((z, arm))

    def refs(path, z, arm, *, seed):
        assert seed == score.epochs.DEVELOPMENT_SEED
        assert (z, arm) in prepared
        return s, s, s, s, 0.0

    monkeypatch.setattr(score.epochs, "prepare", prep)
    monkeypatch.setattr(score.epochs, "read", refs)
    (tmp_path / "campaign.json").write_text("{}")
    monkeypatch.setattr(island_study_report, "_samples", lambda *a, **kw: [])
    monkeypatch.setattr(score.v3, "MODELS", {"model": "fixture"})
    monkeypatch.setattr(
        data,
        "training_prefixes",
        lambda work, seed, *args: (
            [(24, s, 0.0)]
            if seed in data.SPLITS["train"]
            else pytest.fail("leaked labels")
        ),
    )
    monkeypatch.setattr(island_context_model, "fit", lambda *a, **kw: {"n": 8})
    monkeypatch.setattr(
        data,
        "inputs",
        lambda st, w, seed, z, arm: ({"s": s, "c": s}, "native", str(seed)),
    )
    score.fit_candidate(tmp_path, tmp_path, "model", 2)
    score.fit_candidate(tmp_path, tmp_path, "incumbent", 2)
    for seed in data.SPLITS["validation"]:
        for arm in data.ARMS:
            score.validate_arm(tmp_path, tmp_path, seed, arm, 2)
    for arm in score.epochs.ARMS:
        score.validate_controlled(tmp_path, arm, 2)
    score.lock_model(tmp_path, tmp_path, 2)
    selected = data.read_result(tmp_path / "selection.json")
    assert selected["schema"] == "island-fluence-v3-gadi"
    assert "island_v3_study.py" in selected["source_sha256"]
    assert selected["model"] == {"n": 8, "traces": 8}
    assert len(selected["validation"]["model"]) == len(chooser[0][0]["model"]) == 4
    assert (
        len(selected["controlled_validation"]["model"])
        == len(chooser[0][1]["model"])
        == 14
    )
    assert all(r["relative_runtime"] > 0 for r in chooser[0][0]["model"])
    assert len(prepared) == 14
    assert {r["seed"] for r in chooser[0][1]["model"]} == {
        score.epochs.DEVELOPMENT_SEED
    }
    expected = [(seed, arm) for seed in data.DEVELOPMENT for arm in data.ARMS]
    assert calls == expected
    assert len(selected["reserved_original_ics"]) == 8


def test_both_slope_responses_are_scored(tmp_path, monkeypatch):
    """Strong volume agreement cannot hide a failed mass slope prediction."""
    from research.pc_transfer_emulator.validated.run import write

    seed = data.HISTORY_SEEDS[0]
    write(tmp_path / "selection.json", data.signed({"selected": "model", "model": {}}))
    c = np.array([1.0, 10.0])
    s = c * 0.1

    def forecast(study, work, seed, z, arm, threads):
        f = np.array([0.4, 0.6]) if arm == "rising" else np.array([0.6, 0.4])
        return (
            {"s": s, "c": c},
            f,
            {},
            {
                "model_supported": True,
                "native_sha256": "n",
                "ic_sha256": "ic",
                "predicted": score._mean(f, c),
            },
        )

    monkeypatch.setattr(score, "_forecast", forecast)
    monkeypatch.setattr(data, "reference", lambda *args: (np.full_like(c, 0.5), 0.0))
    monkeypatch.setattr(score.v3, "assess", lambda *a: {"scientific_pass": True})
    monkeypatch.setattr(score.v3, "response_check", lambda *a, **kw: {"pass": True})
    score.evaluate(tmp_path, tmp_path, seed, 7.0, 2, with_reference=True)
    value = data.read_result(tmp_path / f"score_seed{seed}_z7.json")["slopes"]
    assert value["predicted"]["volume"] == 0
    assert value["predicted"]["mass"] > 1
    assert not value["within_one_pp"]


def test_training_exposure_ledger_and_isolation(tmp_path, monkeypatch):
    """A signed 1536-direction prefix must close the independent partial-dose ledger."""
    c = np.ones((4,) * 3)
    s = np.zeros_like(c)
    s[0, 0, 0] = 3.0
    seed, arm = data.SPLITS["train"][0], "rising"
    work = tmp_path / "rev"
    monkeypatch.setattr(data, "inputs", lambda *a: ({"s": s, "c": c}, "native", "ic"))
    case = (seed, data.LATE, arm, 1536)
    data.transport(tmp_path, work, *case, 2)
    prefixes = data.training_prefixes(work, seed, arm, s, c, "native", "ic")
    assert [d for d, _, _ in prefixes] == list(data.TRAINING_DOSES)
    for d, x, per_h in prefixes:
        assert abs(s.sum() * d / 32 - ((1 - x) * c).sum() - per_h * c.sum()) < 1e-9
    with pytest.raises(ValueError, match="restricted"):
        data.training_prefixes(
            work, data.SPLITS["validation"][0], arm, s, c, "native", "ic"
        )
    path = work / data.reference_case(*case) / "prefix" / "dose28.npz"
    with np.load(path) as cp:
        ions, state = cp["ions"], json.loads(str(cp["state"]))
    state["escaped"] += 0.125
    state.pop("checksum")
    np.savez(path, ions=ions, state=json.dumps(data.signed(state)))
    with pytest.raises(ValueError, match="ledger"):
        data.training_prefixes(work, seed, arm, s, c, "native", "ic")


def test_historical_focus_compares_same_cells(tmp_path, monkeypatch):
    """Selected and incumbent forecasts are scored at identical historical coordinates."""
    from research.pc_transfer_emulator.validated.run import write

    from . import island_convergence

    (tmp_path / "campaign.json").write_text(json.dumps({"angular": str(tmp_path)}))
    write(
        tmp_path / "selection.json",
        data.signed({"selected": "test", "model": {}, "incumbent": {}}),
    )
    fields = {i: np.full((4,) * 3, v) for i, v in ((96, 0.95), (384, 0.2), (1536, 0.3))}
    native = {"s": np.ones((4,) * 3), "c": np.ones((4,) * 3)}
    monkeypatch.setattr(
        island_convergence,
        "load_case_fields",
        lambda *a: (
            fields,
            native,
            {1536: {"boundary_per_H": 0.1, "pending_per_H": 0.2}},
        ),
    )
    monkeypatch.setattr(
        island_convergence,
        "_track",
        lambda *a: {
            "anchor_ijk": [0, 1, 1],
            "island": {"cells": [{"ijk": [0, 1, 1]}]},
            "shell": {"cells": [{"ijk": [1, 1, 1]}, {"ijk": [1, 1, 0]}]},
        },
    )
    monkeypatch.setattr(score, "_run", lambda *a: (fields[384], {}))
    monkeypatch.setattr(score, "_previous", lambda *a: (fields[96], {}))
    monkeypatch.setattr(
        score.v3, "assess", lambda *a: {"scientific_pass": True, "gates": {}}
    )
    score.historical_focus(tmp_path, tmp_path, 1)
    result = data.read_result(tmp_path / "focus_107097_rising.json")
    assert result["regions"]["shell"]["cells"] == 2
    assert result["regions"]["island"]["values"] == [
        {
            "ijk": [0, 1, 1],
            "d96": 0.95,
            "d384": 0.2,
            "d1536": 0.3,
            "incumbent": 0.95,
            "selected": 0.2,
        }
    ]
    assert result["regions"]["island"]["forecasts"]["selected"][
        "mae_to_1536"
    ] == pytest.approx(0.1)
    assert result["regions"]["island"]["forecasts"]["incumbent"][
        "mae_to_1536"
    ] == pytest.approx(0.65)


def test_controlled_reference_reuse_and_lock_provenance(tmp_path, monkeypatch):
    """A supplied read-only bundle uses the development identity at every coeval."""
    from research.pc_transfer_emulator.validated.run import write

    src = tmp_path / "shared"
    (tmp_path / "campaign.json").write_text(
        json.dumps({"controlled_development_reference": str(src)})
    )
    monkeypatch.setattr(score.v3, "MODELS", {"model": "fixture"})
    fit = {"commit": tmp_path.name, "candidate": "model", "model": {}}
    write(tmp_path / "fit_model.json", data.signed(fit))
    c = np.ones((8,) * 3)

    def read(path, z, arm, *, seed):
        assert path == src
        assert seed == 94788011
        assert seed != score.epochs.SEED
        return c / 2, c, c / 2, c / 2, 0.0

    monkeypatch.setattr(score.epochs, "read", read)
    monkeypatch.setattr(
        score.epochs,
        "prepare",
        lambda *a, **kw: pytest.fail("Cannot alter supplied references"),
    )
    monkeypatch.setattr(score.v3, "predict_native", lambda *a, **kw: (c / 2, {}))
    monkeypatch.setattr(score.v3, "assess", lambda *a: {"scientific_pass": True})
    monkeypatch.setattr(score.v3, "response_check", lambda *a, **kw: {"pass": True})
    for arm in score.epochs.ARMS:
        score.validate_controlled(tmp_path, arm, 2)
    rows = score._controlled_rows(tmp_path, {"model": fit}, {})
    assert len(rows["model"]) == 14
    p = tmp_path / "controlled_dense.json"
    result = data.read_result(p)
    result["results"]["model"][1]["identity"]["seed"] = score.epochs.SEED
    write(p, data.signed(result))
    with pytest.raises(ValueError, match="fingerprints"):
        score._controlled_rows(tmp_path, {"model": fit}, {})
