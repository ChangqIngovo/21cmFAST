"""Exercise staged competition planning and paired scores without cluster access."""

import sys
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest

from . import island_competition_gadi as trial
from . import island_distilled_gadi as g
from . import island_distilled_gadi_train as training
from . import island_geometry_gadi as geometry
from . import island_pbs_recovery as recovery
from . import island_pbs_submit as driver
from . import island_reference_pbs as refs
from . import island_spatial_gadi as spatial
from . import test_island_reference_pbs as raw
from .test_island_response_gadi import _geometry_source, _write


@pytest.mark.parametrize("ready", [False, True])
def test_competition_physical_references(tmp_path, monkeypatch, ready):
    """A fresh comparison needs reference fields but no legacy model fits."""
    args = raw._setup(tmp_path)
    orig = {n: f"original:{n}" for n in refs.v3.data.prior.STUDY_CASES}
    monkeypatch.setattr(refs.original, "schedule_original_cases", lambda *a: orig)
    calls = raw._capture(monkeypatch)
    labels = refs.schedule_references(*args, labels_only=True, training_ready=ready)
    assert not labels.front
    assert set(labels.fields) == set(g.cases())
    assert len(labels.training_fields) == (0 if ready else 8)
    if ready:
        assert not any(
            f"seed{seed}_" in key for key in calls for seed in g.data.SPLITS["train"]
        )
    assert not any(
        "fit" in task or "lock" in task or "reference_manifest" in task
        for task in calls
    )
    assert all(
        call[-1]["resources"] is None
        for call in calls.values()
        if "PCV3_TASK" in call[3] and "seed" in call[3]["PCV3_TASK"]
    )


def _control(args):
    geo = _geometry_source(args, driver.GEOMETRY_REVISION)
    folder = args.root / driver.RESPONSE_REVISION / "response-candidate"
    cfg = g.data.read_result(geo / "campaign.json")
    cfg.update(
        revision=driver.RESPONSE_REVISION,
        control_revision=driver.GEOMETRY_REVISION,
        response=True,
        geometry_source=str(geo),
        geometry_sha256="a",
    )
    _write(folder / "campaign.json", **cfg)
    _write(
        folder / "adopted.json",
        model_identity={"geometry": "a", "response": "b"},
        campaign_checksum=g.data.teacher._checksum(cfg),
    )
    for name in ("geometry.json", "response.json"):
        (folder / name).touch()
    for seed in spatial.FIT_SEEDS:
        for arm in g.data.ARMS:
            for path in spatial.paths(geo / "train", seed, arm):
                path.parent.mkdir(parents=True, exist_ok=True)
                path.touch()
    return folder


@pytest.mark.parametrize("source", ["cold", "geometry", "response"])
def test_staged_competition(tmp_path, monkeypatch, source):
    """Resume late adopters in place and never queue dependency-linked or duplicate fits."""
    args = SimpleNamespace(
        action="competition-candidate",
        root=tmp_path / "root",
        revision="new",
        repo=tmp_path,
        runtime=tmp_path / "runtime",
        study=tmp_path / "study",
        work=tmp_path / g.PARENT,
        previous=tmp_path / g.REFERENCE,
        angular=tmp_path / "angular",
        path_root=tmp_path / "paths",
        forecast=[],
    )
    monkeypatch.delenv("PC_SUCCESSOR_FINE_PATH", raising=False)
    driver._normalize_action(args)
    out = driver._output(args)
    assert out == args.root / "new" / "competition-candidate"
    if source == "response":
        old = _control(args)
        assert driver._resolve_runtime(args) == args.runtime
    elif source == "geometry":
        _geometry_source(args, driver.GEOMETRY_REVISION)

    def inputs(*a, **kw):
        assert kw["labels_only"]
        assert kw["training_ready"] == (source == "response")
        return refs.ReferenceJobs([], [], [], {c: [] for c in g.cases()}, {})

    def train(folder, *a, **kw):
        assert source == "cold"
        assert folder == out / "train"
        assert kw["continuous"]

    monkeypatch.setattr(refs, "schedule_references", inputs)
    monkeypatch.setattr(training, "submit", train)
    monkeypatch.setattr(
        g.campaign.subprocess, "check_output", lambda *a, **kw: "worker"
    )
    cases = {g.case_id(c) for c in g.cases()}
    jobs = {}

    def submit(cmd, **kw):
        task = kw["env"]["PC_DISTILLED_TASK"]
        assert cmd[0] == "qsub"
        assert "-W" not in cmd
        assert task not in jobs.values()
        if task == "adopt":
            assert cmd[cmd.index("-l") + 1].startswith("ncpus=8,mem=64GB,")
        elif task == "report":
            assert len(jobs) == 207
        else:
            assert cmd[cmd.index("-l") + 1].startswith("ncpus=8,mem=48GB,")
            assert task in cases
            assert (out / "competition.json").exists()
        jid = f"{len(jobs) + 1}.gadi-pbs"
        jobs[jid] = task
        return SimpleNamespace(stdout=jid, stderr="", returncode=0)

    def states(ids):
        assert len(ids) <= 32
        cfg = g.data.read_result(out / "campaign.json")
        assert cfg["competition"]
        if source != "cold":
            assert cfg["geometry_sha256"] == "a"
        if source == "response":
            assert cfg["response_sha256"] == "b"
            assert cfg["geometry_source"] == str(old)
        methods, selected = g._report_methods(out, cfg, None)
        assert methods == trial.METHODS
        assert selected == "competition"
        identity = dict(zip(methods, ("a", "b", "c"), strict=True))
        for jid in ids:
            task = jobs[jid]
            if task == "adopt":
                for name in ("emulator", "trajectory", "continuous", *methods):
                    (out / (name + ".json")).touch()
                _write(
                    out / "adopted.json",
                    model_identity=identity,
                    response_heads={},
                    competition_report={"selected": True},
                    campaign_checksum=g.data.teacher._checksum(cfg),
                )
            elif task == "report":
                _write(
                    out / "summary.json",
                    complete=True,
                    output=str(out),
                    expected=206,
                    completed=206,
                    missing=[],
                    model_identity=identity,
                    full_release_passed=False,
                )
            else:
                _write(out / "scores" / (task + ".json"), identity=identity)
        return {j: {"job_state": "F", "Exit_status": 0} for j in ids}

    monkeypatch.setattr(g.campaign, "_pbs", submit)
    monkeypatch.setattr(recovery, "_states", states)
    with pytest.raises(RuntimeError, match="bounded PBS controller"):
        driver.submit(args)
    for _ in range(2):
        assert recovery.recover(args, out) == (None, out / "summary.json")
    assert set(jobs.values()) == cases | {"adopt", "report"}
    for action in ("competition-status", "competition-retry"):
        args.action = action
        driver._normalize_action(args)
        assert driver._output(args) == out
    with pytest.raises(ValueError, match="competition-retry"):
        recovery.retry_geometry(args, out)
    if source == "response":
        receipt = g.data.read_result(old / "adopted.json")
        receipt["model_identity"]["response"] = "swapped"
        _write(old / "adopted.json", **receipt)
        with pytest.raises(ValueError, match="Pinned response identity"):
            recovery.recover(args, out)


def test_competition_thread_limit(monkeypatch):
    """Restore paired control threads after both direct and lazy predictions."""
    active = []

    @contextmanager
    def limit(limits, user_api):
        active.append((limits, user_api))
        try:
            yield
        finally:
            active.pop()

    monkeypatch.setitem(
        sys.modules, "threadpoolctl", SimpleNamespace(threadpool_limits=limit)
    )
    assert trial.predict(lambda: active.copy()) == [(1, "blas")]
    assert not active
    assert (
        list(trial.predict_scales(lambda: (active.copy() for _ in range(2))))
        == [[(1, "blas")]] * 2
    )
    assert not active
    monkeypatch.setitem(sys.modules, "threadpoolctl", None)
    assert trial.predict(lambda: 4) == 4


def _seal(payload):
    return {**payload, "sha256": spatial.cnn._digest(payload)}


@pytest.mark.parametrize("selected", [True, False])
def test_competition_adoption_and_report(tmp_path, monkeypatch, selected, capsys):
    """Only identical rejected fits may reuse paired predictions, without claiming a speed."""
    api = spatial.module(spatial.CANDIDATE)
    seeds = sorted(spatial.FIT_SEEDS)
    inventory = {"schema": "test", "training_seeds": seeds}
    parent = spatial.cnn.package_model(
        {"training_seeds": seeds}, inventory, training={"cases": [{"ic": "fit"}]}
    )
    control = _seal(
        {
            "schema": api.SCHEMA,
            "continuous": True,
            "decoder": "ordered-dose-v1",
            "parent": parent,
            "training_seeds": seeds,
            "spectral_initial_conditions": ["spectral"],
        }
    )

    def derive(model, **head):
        body = {k: v for k, v in model.items() if k != "sha256"}
        body["geometry"] = {**body.get("geometry", {}), **head}
        return _seal(body)

    base = derive(control, control_sha256=control["sha256"])
    previous = derive(
        base,
        base_sha256=base["sha256"],
        response_inventory=inventory,
        fit_report={
            "inventory": {"groups": {}, "accepted": False},
            "spatial": {"accepted": False},
        },
    )
    old = tmp_path / "old"
    out = tmp_path / "competition-candidate"
    spatial.cnn.save(out / "emulator.json", parent)
    api.save(out / "continuous.json", control)
    api.save(old / "geometry.json", base)
    api.save(old / "response.json", previous)
    study = tmp_path / "study"
    _write(study / "campaign.json", parent=str(tmp_path))
    paths = {
        "study": str(study),
        "work": str(tmp_path / g.PARENT),
        "previous": str(tmp_path / g.REFERENCE),
        "coarse": str(tmp_path / "coarse"),
        "fine": str(tmp_path / "fine"),
    }
    _write(out / "reference_plan.json", **paths)
    cfg = dict(
        **paths,
        competition=True,
        response=True,
        geometry=True,
        continuous=True,
        spatial=True,
        revision="new",
        multi_epoch=False,
        runtime=str(tmp_path),
        trained=str(old / "train"),
        geometry_source=str(old),
        geometry_sha256=base["sha256"],
        response_sha256=previous["sha256"],
    )
    _write(out / "campaign.json", **cfg)
    choice = {"method": "residual", "reason": "mock selection", "selected": selected}

    def build(model, trajectories):
        assert model == previous
        assert list(trajectories()) == [1, 2, 3, 4, 5, 6]
        return derive(
            model,
            response_sha256=model["sha256"],
            competition_report=choice,
            **({"competition": {"applied": True}} if selected else {}),
        )

    monkeypatch.setattr(spatial, "adopt", lambda *a, **kw: None)
    monkeypatch.setattr(geometry, "_trajectories", lambda *a: iter(range(1, 7)))
    monkeypatch.setitem(
        sys.modules,
        trial.__package__ + ".island_competition_model",
        SimpleNamespace(build_l256=build),
    )
    g._adopt_validation_models(out, cfg)
    identity = g._adopted_identity(out, cfg)
    assert set(identity) == set(trial.METHODS)
    assert api.load(out / "response.json") == previous
    wrong = derive(previous, response_sha256="swapped", competition_report=choice)
    with pytest.raises(ValueError, match="different response"):
        trial._choice(wrong, previous, control)
    noop = derive(
        previous,
        response_sha256=previous["sha256"],
        competition_report={**choice, "selected": True},
    )
    with pytest.raises(ValueError, match="unchanged"):
        trial._choice(noop, previous, control)
    c = np.ones((8,) * 3)
    s = np.zeros_like(c)
    s[0] = 0.45
    x = 1 - s / c
    cases = [("primary", 17, arm, 6.5, 8) for arm in g.data.ARMS]
    monkeypatch.setattr(g, "cases", lambda full=True: iter(cases))
    monkeypatch.setattr(
        g,
        "inputs_for",
        lambda *a: (
            s,
            c,
            x,
            x,
            0.0,
            {"island": [[0, 0, 0]]},
            {"initial_density_sha256": "independent"},
        ),
    )

    def predictors(output, required, geom, case, source):
        assert (trial.NAME in required) == selected

        def pred(u, v):
            return 1 - u / v, {
                "predicted_unabsorbed": 0.0,
                "relative_photon_residual": 0.0,
            }

        return dict.fromkeys(required, pred)

    monkeypatch.setattr(g, "_spatial_predictors", predictors)
    for case in cases:
        g._worker(out, g.case_id(case), 1)
    score = g._receipt(out, cases[0], identity)
    row = score["methods"][trial.NAME]
    if not selected:
        assert row["reused_from"] == "response"
        assert "median_wall_seconds" not in row
        assert "competition" in score["regions"]["island"]["cells"][0]
    report = g._worker(out, "report", 1)
    assert report["changed_vs_response"] == 0
    assert not report["full_release_checks"]["changed_vs_response"]
    assert not report["full_release_passed"]
    assert (trial.NAME in report["median_over_response_wall"]) == selected
    assert "competition_vs_geometry" in report
    assert "competition_minus_response_by_cohort" in report
    driver.status(out, False)
    assert "Competition changed 0/2" in capsys.readouterr().out
