"""Test adaptive dose refinement and signed, budget-matched rising/falling comparisons."""

import json

import numpy as np
import pytest

from . import final_teacher_check as teacher
from . import island_dose_convergence_gadi as campaign
from . import island_v3_gadi_data as data

REVISION = "1" * 40
ARMS = ("rising", "falling")


def _finite_inputs(arm):
    """Two equal-emission profiles on the same four-cell-per-side density grid."""
    c = np.ones((4, 4, 4))
    s = np.linspace(0.025, 0.875, c.size).reshape(c.shape)
    if arm == "falling":
        s = np.flip(s, axis=0).copy()
    return s, c


def _install_transport(tmp_path, monkeypatch, reserves):
    """Write conserving native-format checkpoints for prescribed unused photons/H."""
    output = tmp_path / "output"
    calls = []

    def field(arm, doses):
        s, c = _finite_inputs(arm)
        ions = s - reserves[arm][doses] * c
        return s, c, ions, float(c.sum() * reserves[arm][doses])

    def baseline(study, fine, arm):
        s, c, ions, escaped = field(arm, 32)
        return s, c, 1 - ions / c, {"escaped": escaped, "pending": 0.0}

    def solve(s, c, z, box, settings, threads, work, identity, *, folded):
        path_length, order, doses = settings
        arm = identity["arm"]
        assert folded
        assert path_length == identity["periods"]
        assert order == 1536
        assert identity["doses"] == doses
        assert identity["seed"] == 107097
        assert identity["experiment"] == "dose_convergence"
        native_s, native_c, ions, escaped = field(arm, doses)
        np.testing.assert_array_equal(s, native_s)
        np.testing.assert_array_equal(c, native_c)
        state = data.signed(
            {
                "identity": identity,
                "completed": doses,
                "escaped": escaped,
                "pending": 0.0,
                "ions_sha256": teacher._digest(ions),
            }
        )
        work.mkdir(parents=True, exist_ok=True)
        np.savez(work / "checkpoint.npz", ions=ions, state=json.dumps(state))
        calls.append((arm, doses))
        x = 1 - ions / c
        return x, {
            "xHI_volume": float(x.mean()),
            "xHI_mass": float(np.average(x, weights=c)),
            "strong_neutral_cells": int(np.count_nonzero(x > 0.9)),
            "emitted_per_H": float(s.sum() / c.sum()),
            "boundary_per_H": float(escaped / c.sum()),
            "pending_per_H": 0.0,
            "relative_photon_residual": 0.0,
        }

    monkeypatch.setattr(campaign, "_baseline", baseline)
    monkeypatch.setattr(teacher, "_solve_doses", solve)

    def run(arm, force128=False, allow256=False):
        return campaign.run(
            tmp_path / "study",
            tmp_path / "fine",
            output,
            arm,
            REVISION,
            1,
            force128=force128,
            allow256=allow256,
        )

    return output, calls, run


def test_adaptive_uses_refined_denominator_and_absolute_floor(tmp_path, monkeypatch):
    """A 5.1% discrepancy fails relative to the finer count; a tiny loss uses the floor."""
    reserves = {
        "rising": {32: 0.001051, 64: 0.001, 128: 0.001},
        "falling": {32: 1.0e-6, 64: 9.2e-7, 128: 9.2e-7},
    }
    output, calls, run = _install_transport(tmp_path, monkeypatch, reserves)
    run("rising")
    run("falling")
    assert calls == [("rising", 64), ("rising", 128), ("falling", 64)]
    rising = data.read_result(output / "rising" / "dose64" / "result.json")
    falling = data.read_result(output / "falling" / "dose64" / "result.json")
    high = data.read_result(output / "rising" / "dose128" / "result.json")
    assert set(high["comparisons"]) == {"32", "64"}
    r = rising["comparisons"]["32"]["inventory"]["unabsorbed"]
    f = falling["comparisons"]["32"]["inventory"]["unabsorbed"]
    assert r["higher_minus_lower_per_H"] == pytest.approx(-0.000051)
    assert r["tolerance_per_H"] == pytest.approx(0.00005)
    assert not r["pass"]
    assert f["tolerance_per_H"] == pytest.approx(1.0e-7)
    assert f["pass"]
    report = campaign.summary(output, REVISION)
    assert report["complete"]
    assert set(report["paired_responses_pp"]) == {"32", "64"}
    assert set(report["paired_response_changes_pp"]) == {"32_to_64"}
    assert not (output / "falling" / "dose128" / "result.json").exists()


def test_force128_records_only_jointly_observed_slopes(tmp_path, monkeypatch):
    """A forced extra dose has a signed paired response only once both arms finish."""
    reserves = {
        "rising": {32: 0.004, 64: 0.004, 128: 0.0038},
        "falling": {32: 0.002, 64: 0.002, 128: 0.0014},
    }
    output, calls, run = _install_transport(tmp_path, monkeypatch, reserves)
    for arm in ARMS:
        run(arm)
    assert calls == [(arm, 64) for arm in ARMS]
    run("rising", force128=True)
    partial = campaign.summary(output, REVISION, force128=True)
    assert not partial["complete"]
    assert partial["pending_doses"]["falling"] == [128]
    assert "128" not in partial["paired_responses_pp"]
    run("falling", force128=True)
    full = campaign.summary(output, REVISION, force128=True)
    assert full["complete"]
    assert set(full["paired_responses_pp"]) == {"32", "64", "128"}
    for metric in ("volume_xhi", "mass_xhi"):
        assert full["paired_responses_pp"]["32"][metric] == pytest.approx(0.2)
        assert full["paired_responses_pp"]["128"][metric] == pytest.approx(0.24)
        assert full["paired_response_changes_pp"]["64_to_128"][metric] == pytest.approx(
            0.04
        )
    assert calls.count(("rising", 128)) == calls.count(("falling", 128)) == 1


def test_modified_result_cannot_be_reused(tmp_path, monkeypatch):
    """A manually changed stored receipt cannot be accepted as a measured response."""
    budget = {32: 0.005, 64: 0.005, 128: 0.005}
    output, _, run = _install_transport(
        tmp_path, monkeypatch, dict.fromkeys(ARMS, budget)
    )
    run("rising")
    path = output / "rising" / "dose64" / "result.json"
    edited = json.loads(path.read_text())
    edited["comparisons"]["32"]["inventory"]["unabsorbed"]["pass"] = False
    path.write_text(json.dumps(edited))
    with pytest.raises(ValueError, match=r"Changed|checksum|receipt"):
        campaign.summary(output, REVISION)


@pytest.mark.parametrize("from_path_archive", [False, True])
def test_baseline_reuses_existing_geometry_only(
    tmp_path, monkeypatch, from_path_archive
):
    """Use the signed 32-dose campaign archive, or the matched path-8 reference when absent."""
    shape = (128,) * 3
    s, c, x = (np.broadcast_to(float(v), shape) for v in (0.7, 1, 0.3))
    ledger = {"escaped": 0.0, "pending": 0.0}
    study, fine = tmp_path / "study", tmp_path / "fine"
    arm = "falling"
    calls = []

    def inputs(source, directory, scenario):
        assert (source, directory, scenario) == ("historical", study, arm)
        return s, c, None if from_path_archive else (x, ledger)

    def read_ref(directory, scenario, periods, directions, submit, capacity):
        assert (directory, scenario, periods, directions) == (fine, arm, 8, 1536)
        assert submit is s
        assert capacity is c
        calls.append((periods, directions))
        return x, ledger, {}

    monkeypatch.setattr(campaign.path, "_inputs", inputs)
    monkeypatch.setattr(campaign.matched, "_read_ref", read_ref)
    monkeypatch.setattr(
        teacher, "_solve_doses", lambda *a, **kw: pytest.fail("reran 32 doses")
    )
    found_s, found_c, found_x, found_ledger = campaign._baseline(study, fine, arm)
    assert found_s is s
    assert found_c is c
    assert found_x is x
    assert found_ledger is ledger
    assert calls == ([(8, 1536)] if from_path_archive else [])


def test_native_64_dose_checkpoint_recovers_after_receipt_loss(tmp_path, monkeypatch):
    """A lost derived receipt can be rebuilt from the completed, conserving native checkpoint."""
    arm = "falling"
    s, c = _finite_inputs(arm)
    folder = tmp_path / "base"
    folder.mkdir()
    x, inventory = teacher._solve_doses(
        s,
        c,
        6.5,
        256.0,
        (8, 1536, 32),
        1,
        folder,
        campaign._identity(arm, s, c, 32),
        folded=True,
    )
    ledger = {
        k: inventory[src] * float(c.sum())
        for k, src in (("escaped", "boundary_per_H"), ("pending", "pending_per_H"))
    }
    monkeypatch.setattr(campaign, "_baseline", lambda *_: (s, c, x, ledger))
    out = tmp_path / "out"
    campaign.run(tmp_path, tmp_path, out, arm, REVISION, 1)
    target = out / arm / "dose64"
    original = data.read_result(target / "result.json")
    checkpoint = target / "checkpoint.npz"
    cp_bytes = checkpoint.read_bytes()
    with np.load(checkpoint, allow_pickle=False) as cp:
        state = json.loads(str(cp["state"]))
        assert state["completed"] == 64
        assert state["ions_sha256"] == teacher._digest(cp["ions"])
        np.testing.assert_allclose(
            s.sum(),
            cp["ions"].sum() + state["escaped"] + state["pending"],
            rtol=2.0e-10,
        )
    (target / "result.json").unlink()
    campaign.run(tmp_path, tmp_path, out, arm, REVISION, 1)
    assert data.read_result(target / "result.json") == original
    assert cp_bytes == checkpoint.read_bytes()


@pytest.mark.parametrize(
    ("reserve128", "expect256"),
    [(0.0007, True), (0.001, False)],
)
def test_256_requires_failed_128_comparison(
    tmp_path, monkeypatch, reserve128, expect256
):
    """Refine only a failed 64-to-128 comparison, and only on the affected arm."""
    reserves = {
        "rising": {32: 0.0012, 64: 0.001, 128: reserve128, 256: 0.00045},
        "falling": {32: 0.001, 64: 0.001},
    }
    output, calls, run = _install_transport(tmp_path, monkeypatch, reserves)
    for arm in ARMS:
        run(arm, allow256=True)
    requested = [("rising", 64), ("rising", 128)]
    if expect256:
        requested.append(("rising", 256))
    assert calls == [*requested, ("falling", 64)]
    report = campaign.summary(output, REVISION, allow256=True)
    assert report["complete"]
    assert report["pending_doses"] == {"rising": [], "falling": []}
    assert set(report["paired_responses_pp"]) == {"32", "64"}
    assert set(report["paired_response_changes_pp"]) == {"32_to_64"}
    record = output / "rising" / "dose256" / "result.json"
    assert record.exists() == expect256
    if expect256:
        final = data.read_result(record)
        assert set(final["comparisons"]) == {"32", "64", "128"}
        assert not final["comparisons"]["128"]["inventory"]["unabsorbed"]["pass"]
    assert not list(output.glob("*/dose512"))


def test_submit_uses_existing_baseline_and_preflights_both_arms(tmp_path, monkeypatch):
    """Reuse a live historic job ID and preflight both dependencies before a worker is queued."""
    study = tmp_path / "study"
    fine = tmp_path / "fine"
    study.mkdir()
    fine.mkdir()
    runtime = tmp_path / "runtime"
    (study / "campaign.json").write_text(json.dumps({"parent": str(runtime)}))
    (fine / "jobs.json").write_text(
        json.dumps(
            {
                "rising_8": [{"job_id": "881.gadi"}],
                "falling_8": [{"job_id": "old.gadi"}],
            }
        )
    )
    available = {"falling"}
    queried = []

    def ready(origin, parent, arm, path):
        assert (origin, parent, path) == (study, fine, 8)
        return arm in available

    def current(record):
        queried.append(record["job_id"])
        return record["job_id"] if record["job_id"] == "881.gadi" else None

    launched = []

    def launch(repo, revision, owner, name, worker, env, deps):
        assert repo == tmp_path
        assert revision == REVISION
        assert worker == campaign.WORKER
        assert env["PC_DOSE_RUNTIME"] == str(runtime)
        assert env["PC_DOSE_ARM"] in ARMS
        launched.append((name, tuple(deps)))

    monkeypatch.setattr(campaign.teachers, "_ready", ready)
    monkeypatch.setattr(campaign.schedule, "current_job", current)
    monkeypatch.setattr(campaign.schedule, "_launch", launch)
    campaign.submit(tmp_path, study, fine, tmp_path / "first", REVISION)
    assert launched == [("doses_rising", ("881.gadi",)), ("doses_falling", ())]
    assert queried == ["881.gadi"]
    available.clear()
    available.add("rising")
    launched.clear()
    with pytest.raises(ValueError, match="Missing active or completed falling"):
        campaign.submit(tmp_path, study, fine, tmp_path / "blocked", REVISION)
    assert not launched
    assert queried == ["881.gadi", "old.gadi"]
