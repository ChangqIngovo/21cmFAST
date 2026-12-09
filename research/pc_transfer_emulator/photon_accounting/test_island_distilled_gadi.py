"""Regression tests for training isolation, matched comparisons and resumable PBS jobs."""

import json
from pathlib import Path

import numpy as np
import pytest

from . import island_distilled_gadi as g


def test_plan_and_teacher_dag(tmp_path: Path):
    """Keep test seeds outside train tasks and register both slopes throughout history."""
    full, late = list(g.cases()), list(g.cases(False))
    assert len(set(full)) == len(full) == 206
    assert len(late) == 8
    assert {x[0] for x in late} == {"primary", "validation"}
    assert not {c[1] for c in full} & set(g.data.SPLITS["train"])
    jobs = g._training_jobs(tmp_path)
    assert len(jobs) == 13
    for key, (receipt, deps, args) in jobs.items():
        assert str(g.TRAIN_SEED) in str(receipt)
        if not key.startswith("training_native"):
            assert deps == (
                "training_native_fid_flat",
                "training_native_fid_" + args[1],
            )
            assert args[0] in g.TRAIN_EPOCHS


def test_train_coevals_and_partial_dose_accounting(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Preserve absolute inventory units and distinguish new full 32-dose labels from prefixes."""
    c = np.full((4, 4, 4), 2.0)
    s = np.ones_like(c)
    monkeypatch.setattr(
        g.data,
        "inputs",
        lambda study, work, seed, z, arm, **opts: (
            {"s": s, "c": c},
            str(seed),
            str(seed),
        ),
    )
    monkeypatch.setattr(g.data, "reference", lambda *args: (s / 3, 2.0))
    monkeypatch.setattr(
        g.data,
        "training_prefixes",
        lambda *args: [(n, s / 2, 0.005) for n in (24, 28, 30, 31)],
    )
    samples = list(g.training(tmp_path, tmp_path, tmp_path))
    assert len(samples) == 50
    assert all(r["seed"] in g.data.SPLITS["train"] for r in samples)
    early = [r for r in samples if r["redshift"] != 6.5]
    assert len(early) == 10
    assert {(r["seed"], r["doses"]) for r in early} == {(g.TRAIN_SEED, 32)}
    for r in samples:
        np.testing.assert_allclose(r["s"], s * (r["doses"] / 32))
        assert r["unabsorbed_per_H"] == (2 / c.sum() if r["doses"] == 32 else 0.005)


def test_score_resume_and_signed_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Expose missing fields, a damaged receipt and genuinely paired signed slope contrasts."""
    s = np.zeros((8, 8, 8))
    s[:3, :, :] = 0.8
    c = np.ones_like(s)

    def pred(source, capacity):
        return 1 - source / capacity, {
            "predicted_unabsorbed": 0.0,
            "relative_photon_residual": 0.0,
        }

    cohorts = [("primary", 17, arm, 6.5, 8) for arm in g.data.ARMS]
    monkeypatch.setattr(g, "cases", lambda full=True: iter(cohorts))
    g._save(tmp_path / "campaign.json", g.data.signed({"multi_epoch": False}))
    ident = {"distilled": "test-a", "front": "test-b"}
    dest = tmp_path / "scores"
    dest.mkdir()
    for i, case in enumerate(cohorts):
        before = g.report(tmp_path, ident, write=False)
        assert before["completed"] == i
        assert not before["all_scientific_gates_pass"]
        field = pred(s, c)[0]
        row = g.score_case(
            case, dict.fromkeys(g.METHODS, pred), (s, c, field, field, 0.0, {}, {})
        )
        g._save(
            dest / (g.case_id(case) + ".json"),
            g.data.signed({**row, "identity": ident}),
        )
    summary = g.report(tmp_path, ident, write=True)
    assert summary["all_scientific_gates_pass"]
    assert (
        summary["slopes"][0]["models"]["distilled"]["volume"]["rising_minus_falling_pp"]
        == 0
    )
    assert g.data.read_result(tmp_path / "summary.json")["complete"]
    path = dest / (g.case_id(cohorts[0]) + ".json")
    doc = json.loads(path.read_text())
    doc["sources"] = {}
    path.write_text(json.dumps(doc))
    with pytest.raises(ValueError, match="Changed"):
        g.report(tmp_path, ident, write=False)


def test_pbs_dependencies_and_existing_labels(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Submit one fit after registered reference jobs and reuse a published native receipt."""
    cfg = {
        k: str(tmp_path / k) for k in ("study", "work", "previous", "fine", "coarse")
    }
    for folder in cfg.values():
        Path(folder).mkdir()
    cfg.update(revision="trial", runtime="runtime", multi_epoch=True)
    native = g._training_jobs(tmp_path)["training_native_fid_flat"][0]
    native.parent.mkdir(parents=True)
    g._save(native, g.data.signed({"seed": g.TRAIN_SEED}))
    calls = {}

    def launch(repo, rev, owner, name, script, env, deps):
        calls[name] = (script, [d for d in deps if d])
        return name

    monkeypatch.setattr(g.campaign, "_launch", launch)
    g.schedule(tmp_path, cfg)
    assert "training_native_fid_flat" not in calls
    for key in g._training_jobs(tmp_path):
        if key.startswith("training_seed"):
            assert len(calls[key][1]) == 1
            assert key in calls["fit"][1]
    case = g.task_id(next(g.cases()))
    assert calls[case][1] == ["fit"]
    assert case in calls["report"][1]
    assert "fit" not in calls["report"][1]


def test_training_epoch_api_disallows_test_seeds(tmp_path: Path):
    """Reject cross-split access before opening native files in either archive."""
    heldout = g.data.HISTORY_SEEDS[0]
    with pytest.raises(ValueError, match="Unregistered"):
        g.data.native_series(
            tmp_path, heldout, "fid_rising", training_epochs=g.TRAIN_EPOCHS
        )
    with pytest.raises(ValueError, match="Unregistered"):
        g.data.inputs(
            tmp_path, tmp_path, heldout, 9.0, "rising", training_epochs=g.TRAIN_EPOCHS
        )
    with pytest.raises(ValueError, match="old prospective"):
        g.data.inputs(tmp_path, tmp_path, g.TRAIN_SEED, 9.0, "rising")


def test_fitted_gadi_checkpoint_serves_native_arrays(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Exercise the actual two-head fit, serialization and inference on a miniature training stream."""
    from . import island_distilled_emulator as serving
    from . import island_distilled_field as field

    rng = np.random.default_rng(172104)
    density = rng.uniform(0.7, 1.3, size=(6, 6, 6))
    examples = []
    for seed, scale in zip(
        g.data.SPLITS["train"], [0.65, 0.76, 0.85, 0.93], strict=True
    ):
        s = density * scale
        examples.append(
            {
                "seed": seed,
                "arm": "falling",
                "doses": 32,
                "native_sha": str(seed),
                "ic": str(seed),
                "s": s,
                "c": density,
                "xhi": 1 - s / density,
                "redshift": 6.5,
                "box_len": 12.0,
                "periods": 8,
                "unabsorbed_per_H": 0.0,
            }
        )
    monkeypatch.setattr(g, "training", lambda *_: iter(examples))
    actual_fit = field.fit
    monkeypatch.setattr(
        field,
        "fit",
        lambda samples, *, training_seeds: actual_fit(
            samples, training_seeds=training_seeds, steps=2
        ),
    )
    g.fit(tmp_path, tmp_path, tmp_path, extra=None)
    model = serving.load(tmp_path / "emulator.json")
    assert model["training"]["redshifts"] == [6.5]
    forecast, audit = serving.predict(
        model, examples[0]["s"], density, redshift=6.5, box_len=12.0, periods=8
    )
    assert np.isfinite(forecast).all()
    assert audit["relative_photon_residual"] < 1e-9


def test_standalone_provisions_only_missing_training_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """An empty workspace can train without a reference campaign, old model or held-out seed."""
    from . import island_distilled_gadi_train as st

    output = tmp_path / "run"
    study = tmp_path / "absent-study"
    archive = tmp_path / "absent-previous"
    calls = {}

    def launch(repo, rev, owner, name, script, env, deps, **opts):
        if name == "standalone_fit":
            assert "ncpus=1," in opts["resources"]
        calls[name] = [x for x in deps if x]
        return name

    monkeypatch.setattr(g.campaign, "_launch", launch)
    st.submit(output, study, archive, "revision", tmp_path / "runtime")
    assert len([k for k in calls if "_native_" in k]) == 12
    assert len([k for k in calls if "_label_" in k]) == 8
    assert len(calls) == 21
    cfg = g.data.read_result(output / "campaign.json")
    assert {r["seed"] for r in cfg["cases"]} == set(g.data.SPLITS["train"])
    assert (
        "standalone_native_1295033862_fid_flat"
        in calls["standalone_label_1295033862_rising"]
    )
    assert set(calls["standalone_fit"]) == {n for n in calls if "_label_" in n}
    assert not (output / "emulator.json").exists()
    st.monitor(output, wait=False)


def test_standalone_reuses_existing_coevals_individually(tmp_path: Path):
    """Reuse original flat/slope inputs even when only one matched teacher is missing."""
    from . import island_distilled_gadi_train as st

    study, archive, output = tmp_path / "study", tmp_path / "archive", tmp_path / "out"
    chosen = g.data.SPLITS["train"][0]
    for seed in g.data.SPLITS["train"]:
        for arm in g.data.ARMS:
            ref = archive / g.data.reference_case(seed, 6.5, arm, 1536)
            native = st._matched(study, seed, arm)
            if (seed, arm) != (chosen, "falling"):
                ref.mkdir(parents=True)
                (ref / "result.json").touch()
                native.mkdir(parents=True)
                for name in ("match.json", "stock_receipt.json", "native.npz"):
                    (native / name).touch()
    old = st._original(study, chosen, "fid_flat")
    old.mkdir(parents=True)
    for n in ("native_run.json", "z6.5.json", "z6.5.npz"):
        (old / n).touch()
    cfg = st.design(output, study, archive, "revision", tmp_path / "runtime")
    tasks = st._jobs(cfg, output)
    assert set(tasks) == {
        f"standalone_native_{chosen}_fid_falling",
        f"standalone_label_{chosen}_falling",
        "standalone_fit",
    }
    assert tasks[f"standalone_label_{chosen}_falling"][1] == [
        f"standalone_native_{chosen}_fid_falling"
    ]


def test_standalone_fit_and_example_without_incumbent(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    """Train both heads, read the signed weights and execute the native example on the fit worker."""
    from . import island_distilled_field as field
    from . import island_distilled_gadi_train as st

    output = tmp_path / "run"
    output.mkdir()
    cfg = st.design(
        output,
        tmp_path / "no-study",
        tmp_path / "no-archive",
        "rev",
        tmp_path / "runtime",
    )
    g._save(output / "campaign.json", g.data.signed(cfg))
    c = np.random.default_rng(123410).uniform(0.8, 1.2, size=(6, 6, 6))
    samples = []
    for i, row in enumerate(cfg["cases"]):
        s = c * (0.65 + 0.035 * i)
        samples.append(
            {
                **row,
                "s": s,
                "c": c,
                "xhi": 1 - s / c,
                "unabsorbed_per_H": 0.0,
                "doses": 32,
                "redshift": 6.5,
                "periods": 8,
                "box_len": 256.0,
                "ic": str(row["seed"]),
                "native_sha": str(i),
            }
        )
    first = cfg["cases"][0]
    native = (
        st._matched(Path(first["source"]), first["seed"], first["arm"]) / "native.npz"
    )
    native.parent.mkdir(parents=True)
    np.savez(native, s=samples[0]["s"], c=c)
    monkeypatch.setattr(st, "_samples", lambda _: iter(samples))
    actual = field.fit
    monkeypatch.setattr(
        field,
        "fit",
        lambda stream, *, training_seeds: actual(
            stream, training_seeds=training_seeds, steps=2
        ),
    )
    g._worker(output, "standalone_fit", 1)
    assert st._done(output)
    receipt = g.data.read_result(output / "trained.json")
    assert receipt["example_input"] == str(native)
    with np.load(receipt["example_output"], allow_pickle=False) as saved:
        assert saved["xHI"].shape == c.shape
        assert json.loads(str(saved["diagnostics"]))["relative_photon_residual"] < 1e-9
    assert not (tmp_path / "no-study").exists()


def test_each_shared_training_stage_waits_only_for_its_own_reference(
    tmp_path, monkeypatch
):
    """Let each prefix replay begin as soon as its own high-order label is ready."""
    from . import island_distilled_gadi_train as st
    from . import island_spatial_gadi as spatial

    pairs = {
        (s, a): [f"ref-{s}-{a}"] for s in g.data.SPLITS["train"] for a in g.data.ARMS
    }
    calls = {}

    def launch(repo, rev, owner, name, script, env, deps, **options):
        assert options["check_dependencies"]
        calls[name] = set(filter(None, deps))
        return name

    monkeypatch.setattr(g.campaign, "_launch", launch)
    st.submit(
        tmp_path / "train",
        tmp_path / "study",
        tmp_path / "work",
        "rev",
        tmp_path / "runtime",
        upgraded=True,
        shared_reference_jobs=pairs,
    )
    stages = {
        f"standalone_{spatial.job(s, a)}"
        for s in spatial.FIT_SEEDS
        for a in g.data.ARMS
    }
    assert set(calls) == stages | {"standalone_fit"}
    for s in spatial.FIT_SEEDS:
        for a in g.data.ARMS:
            assert calls[f"standalone_{spatial.job(s, a)}"] == set(pairs[s, a])
    assert calls["standalone_fit"] == stages | {
        j for ids in pairs.values() for j in ids
    }
