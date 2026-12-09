"""Cover a cold-start scheduler without requiring cluster access or coeval cubes."""

import json

import pytest

from . import island_reference_pbs as refs


def _setup(tmp_path):
    study = tmp_path / refs.paths.STUDY_COMMIT
    study.mkdir()
    runtime = tmp_path / "runtime"
    (study / "campaign.json").write_text(
        json.dumps({"commit": study.name, "parent": str(runtime)})
    )
    return (
        tmp_path / "repo",
        study,
        tmp_path / "angular",
        runtime,
        tmp_path / refs.distilled.REFERENCE,
        tmp_path / refs.distilled.PARENT,
        tmp_path / "fine",
        tmp_path / "coarse",
        tmp_path / "scoring",
        "new",
    )


def _capture(monkeypatch):
    submitted = {}

    def submit(repo, revision, owner, name, worker, env, deps=(), **kw):
        key = f"{owner.name}:{name}"
        submitted[key] = (revision, worker, tuple(deps), env, kw)
        return key

    monkeypatch.setattr(refs.successor, "_launch", submit)
    return submitted


def test_cold_reference_graph(tmp_path, monkeypatch):
    """Allow every independent q384/q1536 field and source history to run immediately."""
    args = _setup(tmp_path)
    orig = {n: f"original:{n}" for n in refs.v3.data.prior.STUDY_CASES}
    orig[refs.original.FOCUS_CASE] = "original:focus"
    orig["report"] = "original:report"
    monkeypatch.setattr(refs.original, "schedule_original_cases", lambda *a: orig)
    monkeypatch.delenv("PC_SPATIAL_REFERENCE_LANES", raising=False)
    calls = _capture(monkeypatch)
    result = refs.schedule_references(*args)
    assert all(options["check_dependencies"] for *_, options in calls.values())
    v3, front, score = (args[i].name for i in (5, 4, 8))
    expected = list(refs.distilled.cases())
    assert set(result.fields) == set(expected)
    assert len(result.training_fields) == 8
    # Every history starts individually with no hold on legacy training or on a sibling.
    for t in refs.v3._plan("history", refs.v3.data.HISTORY_SEEDS)[-3]:
        assert calls[f"{v3}:{refs.v3._name(t)}"][2] == ()
    for case in expected:
        cohort, seed, arm, z, _length = case
        if cohort != "history":
            continue
        fields = {
            f"{v3}:{refs.v3._name(('transport', seed, z, arm, q))}" for q in (384, 1536)
        }
        assert set(result.fields[case]) == fields
        for field in fields:
            assert calls[field][0] == v3
            assert calls[field][3]["PCV3_PARENT"] == str(args[3])
            assert calls[field][4]["registry"] == "jobs"
            assert calls[field][4]["resources"] is None
            assert set(calls[field][2]) == {
                f"{v3}:native_{seed}_fid_flat",
                f"{v3}:native_{seed}_fid_{arm}",
            }
    for (seed, arm), jobs in result.training_fields.items():
        fine = (
            f"{v3}:{refs.v3._name(('transport', seed, refs.v3.data.LATE, arm, 1536))}"
        )
        parent = orig[refs.v3.data.prior.prospective_name(seed, arm, 384)]
        assert set(jobs) == {parent, fine}
        assert calls[fine][2] == (parent,)
    assert calls[f"{score}:reference_manifest"][2] == (f"{v3}:lock",)
    assert result.front == [f"{front}:fit"]
    assert f"{score}:reference_manifest" in calls[f"{front}:fit"][2]
    assert "original:report" not in calls[f"{v3}:lock"][2]
    assert {k for k in calls if k.startswith("coarse:")} == {
        f"coarse:{arm}_{period}_d384"
        for arm in refs.v3.data.ARMS
        for period in (12, 16)
    }
    assert result.fields["historical", 107097, "rising", 6.5, 8] == ["original:focus"]
    assert set(result.fields["historical", 107097, "rising", 6.5, 12]) == {
        "original:focus",
        "fine:rising_12",
        "coarse:rising_12_d384",
    }
    assert result.fields["historical", 107097, "falling", 6.5, 8] == ["fine:falling_8"]
    assert not calls["coarse:rising_12_d384"][2]
    # Every new calculation is a transitive prerequisite of the published selection/fields.
    reachable = set()

    def visit(key):
        if key in reachable or key not in calls:
            return
        reachable.add(key)
        for j in calls[key][2]:
            visit(j)

    for k in result.validation:
        visit(k)
    assert reachable == set(calls)


def test_reference_lanes_optional(monkeypatch, tmp_path):
    """An explicitly requested cap bounds concurrency while leaving physical edges intact."""
    monkeypatch.setattr(refs.original, "schedule_original_cases", lambda *a: {})
    monkeypatch.setenv("PC_SPATIAL_REFERENCE_LANES", "2")
    args = _setup(tmp_path)
    calls = _capture(monkeypatch)
    refs.schedule_references(*args)
    late = list(refs.v3._plan("history", refs.v3.data.HISTORY_SEEDS)[0])
    keys = [f"{args[5].name}:{refs.v3._name(t)}" for t in late]
    assert calls[keys[0]][2] == ()
    assert calls[keys[1]][2] == ()
    assert calls[keys[2]][2] == (keys[0],)


def test_quick_reuses_entire_late_archive(tmp_path, monkeypatch):
    """A complete late archive adds no PBS jobs or history directories."""
    args = _setup(tmp_path)
    study, previous, work, fine, coarse, output = (args[i] for i in (1, 4, 5, 6, 7, 8))
    monkeypatch.setattr(refs.original, "schedule_original_cases", lambda *a: {})
    calls = _capture(monkeypatch)
    work.mkdir()
    for p in ("selection.json", "fit_monotone_surrogate.json"):
        (work / p).touch()
    for task in refs.v3._plan("history", refs.v3.data.HISTORY_SEEDS)[0]:
        dest = refs.v3._receipt(work, task)
        dest.parent.mkdir()
        dest.write_text(
            json.dumps(
                refs.v3.data.signed(
                    {
                        "identity": {
                            "case": refs.v3._name(task),
                            "commit": work.name,
                            "settings": [8, 1536, 32],
                        },
                        "method": "folded_transport",
                    }
                )
            )
        )
        (dest.parent / "checkpoint.npz").touch()
    previous.mkdir()
    spec = {
        "study": str(study),
        "work": str(work),
        "fine": str(fine),
        "coarse": str(coarse),
        "revision": previous.name,
        "parent": "dummy",
    }
    (previous / "campaign.json").write_text(json.dumps(spec))
    (previous / "front.json").touch()
    result = refs.schedule_references(*args, late_only=True)
    assert not result.validation
    assert not result.training
    assert not result.front
    assert len(result.fields) == 8
    assert not any(result.fields.values())
    assert len(result.training_fields) == 8
    assert not any(result.training_fields.values())
    assert calls == {}
    assert (output / "reference_plan.json").is_file()
    assert not fine.exists()
    assert not coarse.exists()


def test_front_manifest_computed_after_parent_lock(tmp_path, monkeypatch):
    """Defer the pinned front manifest until the actual V3 digest exists."""
    args = _setup(tmp_path)
    work, previous, output = args[5], args[4], args[8]
    monkeypatch.setattr(refs.original, "schedule_original_cases", lambda *a: {})
    _capture(monkeypatch)
    refs.schedule_references(*args, late_only=True)
    assert not (previous / "campaign.json").is_file()
    monkeypatch.setattr(
        refs.successor, "_parent", lambda *a: (work, {"bundle_sha256": "frozen_digest"})
    )
    refs.prepare_front(output)
    assert (
        json.loads((previous / "campaign.json").read_text())["parent"]
        == "frozen_digest"
    )


def test_legacy_partial_path_reads_only_state(tmp_path):
    """Recognize an old finished checkpoint and resubmit a partially completed path."""
    import numpy as np

    arg = (tmp_path / "study", tmp_path / "fine", "rising", 12, 1536)
    folder = refs.paths.path.case_dir(arg[1], "historical", *arg[2:])
    folder.mkdir(parents=True)
    identity = {
        "cohort": "historical",
        "seed": 107097,
        "arm": "rising",
        "z": 6.5,
        "periods": 12,
        "directions": 1536,
        "doses": 32,
    }
    for dose in (31, 32):
        state = {"completed": dose, "identity": identity}
        state["checksum"] = refs.paths.path.teacher._checksum(state)
        # No cube is needed to decide what to queue. It is checked by the score worker.
        np.savez(folder / "checkpoint.npz", state=json.dumps(state))
        assert refs._path_exists(*arg) == (dose == 32)


def test_partial_folded_and_zero_emission_references(tmp_path, monkeypatch):
    """A signed folded field needs its checkpoint. Zero-emission fields need no cube."""
    args = _setup(tmp_path)
    work = args[5]
    task = refs.v3._plan("late", refs.v3.data.HISTORY_SEEDS)[0][0]
    receipt = refs.v3._receipt(work, task)
    receipt.parent.mkdir(parents=True)
    ident = {
        "commit": work.name,
        "case": refs.v3._name(task),
        "settings": [8, 1536, 32],
    }
    for method in ("exact_zero_emission", "folded_transport"):
        receipt.write_text(
            json.dumps(refs.v3.data.signed({"identity": ident, "method": method}))
        )
        if method == "exact_zero_emission":
            refs._check_v3_archives(work, True)
    monkeypatch.setattr(
        refs.original,
        "schedule_original_cases",
        lambda *a: pytest.fail("PBS submitted"),
    )
    with pytest.raises(FileNotFoundError) as err:
        refs.schedule_references(*args, late_only=True)
    assert str(receipt.parent / "checkpoint.npz") in str(err.value)


def test_ready_history_requires_each_native_epoch(tmp_path):
    """The pinned native worker exits on an existing signed ready receipt."""
    work = tmp_path
    seed, scenario = refs.v3.data.HISTORY_SEEDS[0], "fid_flat"
    receipt = refs.v3._receipt(work, ("native", seed, scenario))
    receipt.parent.mkdir(parents=True)
    epochs = refs.v3.data.EPOCHS
    receipt.write_text(
        json.dumps(
            refs.v3.data.signed({"seed": seed, "scenario": scenario, "epochs": epochs})
        )
    )
    (receipt.parent / "native_run.json").touch()
    for z in epochs:
        (receipt.parent / f"z{z:g}.json").touch()
        (receipt.parent / f"z{z:g}.npz").touch()
    refs._check_v3_archives(work, False)
    missing = receipt.parent / f"z{epochs[-1]:g}.npz"
    missing.unlink()
    with pytest.raises(FileNotFoundError) as err:
        refs._check_v3_archives(work, False)
    assert str(missing) in str(err.value)
    refs._check_v3_archives(work, True)
