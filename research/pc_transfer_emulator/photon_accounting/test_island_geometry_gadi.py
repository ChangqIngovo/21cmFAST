"""Test the geometry comparison from submission to scientific reporting."""

from types import SimpleNamespace

import numpy as np
import pytest

from . import island_distilled_gadi as g
from . import island_distilled_gadi_train as train
from . import island_geometry_gadi as geo
from . import island_pbs_recovery as recovery
from . import island_pbs_submit as driver
from . import island_reference_pbs as refs
from . import island_spatial_gadi as spatial


def _write(path, **values):
    path.parent.mkdir(exist_ok=True, parents=True)
    g._save(path, g.data.signed(values))


def _prior(args, revision):
    prior = args.root / revision / "spatial-candidate" / "train"
    _write(
        prior / "campaign.json",
        spatial=True,
        continuous=True,
        revision=revision,
        study=str(args.study),
        archive=str(args.work),
        runtime=str(args.runtime),
    )
    _write(prior / "trained.json", model=str(prior / "continuous.json"))
    for name in (
        "continuous.json",
        "trajectory.json",
        "emulator.json",
        "example_xHI.npz",
    ):
        (prior / name).touch()
    for seed in spatial.FIT_SEEDS:
        for arm in g.data.ARMS:
            for path in spatial.paths(prior, seed, arm):
                path.parent.mkdir(exist_ok=True, parents=True)
                path.touch()
    return prior


@pytest.mark.parametrize("reuse", [None, "new", driver.CONTROL_REVISION])
def test_isolated_geometry_waves(tmp_path, monkeypatch, reuse):
    """Keep independent queues and reuse frozen training only when complete."""
    args = SimpleNamespace(
        action="geometry-candidate",
        revision="new",
        root=tmp_path / "out",
        forecast=[],
        repo=tmp_path / "repo",
        runtime=tmp_path / "runtime",
        angular=tmp_path / "angles",
        study=tmp_path / "study",
        work=tmp_path / g.PARENT,
        previous=tmp_path / g.REFERENCE,
        path_root=tmp_path / "paths",
    )
    monkeypatch.delenv("PC_SUCCESSOR_FINE_PATH", raising=False)
    driver._normalize_action(args)
    out = driver._output(args)
    assert out == args.root / "new" / "geometry-candidate"
    assert args.action == "spatial-candidate"
    with pytest.raises(RuntimeError, match="bounded PBS controller"):
        driver.submit(args)
    prior = _prior(args, reuse) if reuse else None
    monkeypatch.setattr(
        refs,
        "schedule_references",
        lambda *a, **kw: refs.ReferenceJobs(
            [], [], [], {case: [] for case in g.cases()}, {}
        ),
    )

    def train_control(trained, *a, **opts):
        assert not reuse
        assert opts["continuous"]
        assert opts["upgraded"]
        assert trained == out / "train"

    monkeypatch.setattr(train, "submit", train_control)
    monkeypatch.setattr(
        g.campaign.subprocess, "check_output", lambda *a, **kw: "worker"
    )
    methods = (*g.METHODS, spatial.PRIMARY, spatial.CANDIDATE, geo.NAME)
    identity = dict.fromkeys(methods, "hash")
    fields = {g.case_id(case) for case in g.cases()}
    jobs = {}

    def submit(cmd, **kw):
        assert cmd[0] == "qsub"
        assert "-W" not in cmd
        task = kw["env"]["PC_DISTILLED_TASK"]
        if task == "adopt":
            assert (
                cmd[cmd.index("-l") + 1]
                == "ncpus=8,mem=40GB,jobfs=8GB,walltime=24:00:00"
            )
        elif task == "report":
            assert all((out / "scores" / (c + ".json")).exists() for c in fields)
        else:
            assert task in fields
            assert (out / "geometry.json").exists()
        assert task not in jobs.values()
        jid = f"{len(jobs) + 1}.gadi-pbs"
        jobs[jid] = task
        return SimpleNamespace(stdout=jid, returncode=0, stderr="")

    def finished(ids):
        assert len(ids) <= 32
        cfg = g.data.read_result(out / "campaign.json")
        assert cfg["continuous"]
        assert cfg["geometry"]
        assert cfg["trained"] == str(prior if reuse else out / "train")
        for jid in ids:
            task = jobs[jid]
            if task == "adopt":
                for name in ("emulator", "trajectory", "continuous", "geometry"):
                    (out / (name + ".json")).touch()
                _write(
                    out / "adopted.json",
                    campaign_checksum=g.data.teacher._checksum(cfg),
                    model_identity=identity,
                )
            elif task == "report":
                _write(
                    out / "summary.json",
                    complete=True,
                    completed=206,
                    expected=206,
                    output=str(out),
                    model_identity=identity,
                    missing=[],
                    full_release_passed=False,
                )
            else:
                _write(out / "scores" / (task + ".json"), identity=identity)
        return {jid: {"job_state": "F", "Exit_status": 0} for jid in ids}

    monkeypatch.setattr(g.campaign, "_pbs", submit)
    monkeypatch.setattr(recovery, "_states", finished)
    for _ in range(2):
        assert recovery.recover(args, out) == (None, out / "summary.json")
    assert set(jobs.values()) == fields | {"adopt", "report"}
    if prior:
        (prior / "continuous.json").unlink()
        with pytest.raises(ValueError, match="Missing pinned"):
            recovery.recover(args, out)
    args.action = "geometry-status"
    driver._normalize_action(args)
    assert driver._output(args) == out


def test_geometry_scores(tmp_path, monkeypatch):
    """Report regressions and ensure the control cannot satisfy a failed trial."""
    cfg = {"spatial": True, "continuous": True, "geometry": True, "multi_epoch": False}
    _write(tmp_path / "campaign.json", **cfg)
    cases = [("primary", 17, a, 6.5, 8) for a in g.data.ARMS]
    monkeypatch.setattr(g, "cases", lambda full=True: iter(cases))
    baseline = (*g.METHODS, spatial.PRIMARY, spatial.CANDIDATE)
    with pytest.raises(ValueError, match="Incomplete geometry"):
        g.report(tmp_path, dict.fromkeys(baseline, "hash"), write=False)
    methods = (*baseline, geo.NAME)
    identity = dict.fromkeys(methods, "hash")
    c = np.ones((8,) * 3)
    s = np.zeros_like(c)
    s[:3] = 0.85

    def pred(s, c):
        return 1 - s / c, {"predicted_unabsorbed": 0.0, "relative_photon_residual": 0.0}

    for i, case in enumerate(cases):
        row = g.score_case(
            case,
            dict.fromkeys(methods, pred),
            (s, c, pred(s, c)[0], pred(s, c)[0], 0.0, {}, {}),
        )
        row["methods"][(spatial.CANDIDATE, geo.NAME)[i]]["gates"]["grid"] = False
        _write(
            tmp_path / "scores" / (g.case_id(case) + ".json"), identity=identity, **row
        )
    report = g.report(tmp_path, identity, write=True)
    assert report["selected"] == geo.NAME
    assert report["geometry_vs_continuous"]["grid"] == {
        "gained": 1,
        "lost": 1,
        "unchanged": 0,
    }
    assert not report["all_scientific_gates_pass"]


def test_geometry_lineage(tmp_path, monkeypatch):
    """Reject a replaced trajectory, mismatched parent or missing calibration IC."""
    from . import island_geometry_model as proposal
    from . import island_latent_trajectory as api

    y = np.ones((4,) * 3)
    row = {
        "seed": spatial.FIT_SEEDS[0],
        "arm": "rising",
        "native_sha256": "native",
        "ic_sha256": "ic",
        "periods": 8,
        "directions": 1536,
        "redshift": 6.5,
        "box_len": 256.0,
        "xhi_stages": [y],
    }
    case = {
        "seed": row["seed"],
        "arm": "rising",
        "doses": 32,
        "redshift": 6.5,
        "ic": "ic",
        "native_sha": "native",
        "xhi_sha256": g.data.teacher._digest(y),
    }
    seeds = sorted(spatial.FIT_SEEDS)
    parent = spatial.cnn.package_model(
        {"schema": proposal.cnn.SCHEMA, "training_seeds": seeds},
        {"training_seeds": seeds},
        training={"cases": [case]},
    )
    payload = {
        "schema": api.SCHEMA,
        "decoder": "ordered-dose-v1",
        "continuous": True,
        "parent": parent,
        "training_seeds": seeds,
        "spectral_initial_conditions": ["calibration"],
    }
    control = {**payload, "sha256": spatial.cnn._digest(payload)}
    api.save(tmp_path / "continuous.json", control)
    monkeypatch.setattr(spatial, "trajectories", lambda trained: iter([row]))

    def build(m, iter_rows):
        assert list(iter_rows()) == [row]
        return proposal.package(m, {})

    monkeypatch.setattr(proposal, "build_l256", build, raising=False)
    geo.fit(tmp_path, tmp_path / "train")
    identity = geo.identity(tmp_path, control)
    assert identity == api.load(tmp_path / "geometry.json")["sha256"]
    assert api.load(tmp_path / "continuous.json") == control
    with pytest.raises(ValueError, match="registered continuous"):
        geo.identity(tmp_path, {**control, "spectral_initial_conditions": ["other"]})
    row["ic_sha256"] = "other"
    with pytest.raises(ValueError, match="training trajectory"):
        list(geo._trajectories(tmp_path, control))
    with pytest.raises(ValueError, match="overlapping"):
        g._spatial_predictors(
            tmp_path,
            {geo.NAME: identity},
            {},
            ("history",),
            {"initial_density_sha256": "ic"},
        )


def test_geometry_training_worker_and_prediction(tmp_path, monkeypatch):
    """Load all six signed mini-cubes and run four exposures through the PBS fit and sweep."""
    from . import island_distilled_field as field
    from . import island_latent_trajectory as api
    from . import island_trajectory_data as records

    rng = np.random.default_rng(7191)
    train_dir = tmp_path / "train"
    nominal = []
    stages = np.array([0, *spatial.STAGES])
    for seed in spatial.FIT_SEEDS:
        for arm in g.data.ARMS:
            c = rng.uniform(0.8, 1.2, (8,) * 3)
            s = c * rng.uniform(0.05, 0.85, c.shape)
            fields = 1.0 - stages[:, None, None, None] / 32.0 * s / c
            source = f"{seed}_{arm}"
            geo_args = {"redshift": g.data.LATE, "box_len": 256.0, "periods": 8}
            row = {"s": s, "c": c, "seed": seed, "arm": arm, "doses": 32, **geo_args}
            path, receipt = spatial.paths(train_dir, seed, arm)
            path.parent.mkdir(parents=True)
            g.data.teacher.archive(
                path,
                **row,
                directions=1536,
                stages=stages,
                xhi_stages=fields,
                unabsorbed_per_H=np.zeros(len(stages)),
                native_sha256=source,
                ic_sha256=str(seed),
            )
            _write(receipt, sha256=records._file_digest(path))
            nominal.append(
                {
                    **row,
                    "unabsorbed_per_H": 0.0,
                    "xhi": fields[-1],
                    "ic": str(seed),
                    "native_sha": source,
                }
            )
    fit_cnn = field.fit
    monkeypatch.setattr(
        field, "fit", lambda samples, **kw: fit_cnn(samples, steps=2, **kw)
    )
    g.fit(
        tmp_path,
        tmp_path,
        tmp_path,
        extra=None,
        sample_factory=lambda: iter(nominal),
        training_seeds=spatial.FIT_SEEDS,
    )
    parent = spatial.cnn.load(tmp_path / "emulator.json")
    assert set(parent["inventory"]["training_seeds"]) == set(spatial.FIT_SEEDS)
    payload = {
        "schema": api.SCHEMA,
        "training_seeds": sorted(spatial.FIT_SEEDS),
        "continuous": True,
        "decoder": "ordered-dose-v1",
        "parent": parent,
        "spectral_initial_conditions": ["calibration"],
    }
    control = {**payload, "sha256": spatial.cnn._digest(payload)}
    api.save(tmp_path / "continuous.json", control)
    geo.fit(tmp_path, train_dir)
    path = tmp_path / "geometry.json"
    candidate, _ = spatial.dispatch(path)
    assert candidate["geometry"]["volumes"] == 24
    assert candidate["parent"]["sha256"] == parent["sha256"]
    sha = geo.identity(tmp_path, control)
    predictor = g._spatial_predictors(
        tmp_path,
        {geo.NAME: sha},
        geo_args,
        ("history",),
        {"initial_density_sha256": "independent"},
    )[geo.NAME]
    (field_x, audit), stats = predictor.sweep(s, c)
    direct, direct_audit = predictor(s, c)
    np.testing.assert_allclose(field_x, direct, atol=1.0e-12, rtol=0.0)
    assert stats["response"]["pass"]
    assert audit["relative_photon_residual"] < 1.0e-9
    assert direct_audit["model_sha256"] == sha
    path_before = path.read_bytes()
    geo.fit(tmp_path, train_dir)
    assert path.read_bytes() == path_before


@pytest.mark.parametrize("outcome", ["failed", "missing", "receipt", "live"])
def test_geometry_retry_drains_and_probes(tmp_path, monkeypatch, outcome):
    """No repeat of a live worker or completed field, no implicit retry after failure."""
    args = SimpleNamespace(action="geometry-candidate", revision="new", root=tmp_path)
    driver._normalize_action(args)
    out = driver._output(args)
    monkeypatch.setattr(
        g.campaign.subprocess, "check_output", lambda *a, **kw: "worker"
    )
    jobs = {}
    state_calls = []

    def scheduler(cmd, **kw):
        assert cmd[0] == "qsub"
        assert "-W" not in cmd
        task = kw["env"]["CASE"]
        if task in jobs.values():
            assert task == "failed"
            assert (out / "ready").exists()
            assert (out / "busy").exists()
            assert not (out / task).exists()
        job = f"{len(jobs) + 1}.gadi-pbs"
        jobs[job] = task
        return SimpleNamespace(returncode=0, stdout=job, stderr="")

    def states(ids):
        state_calls.append(tuple(ids))
        result = {}
        for job in ids:
            task = jobs[job]
            if task == "failed" and job == "1.gadi-pbs":
                if outcome == "receipt":
                    (out / task).touch()
                result[job] = {
                    "job_state": "F",
                    "Exit_status": 0 if outcome == "missing" else 1,
                }
            elif task == "busy" and len(state_calls) < 3:
                result[job] = {"job_state": "R"}
            else:
                (out / task).touch()
                result[job] = {"job_state": "F", "Exit_status": 0}
        return result

    def planner(_args):
        todo = [
            g.campaign._launch(tmp_path, "new", out, name, "trial.pbs", {"CASE": name})
            for name in ("failed", "ready", "busy")
            if not (out / name).exists()
        ]
        return (todo[-1] if todo else None), out

    def current_job(attempt):
        assert attempt["job_id"] == "1.gadi-pbs"
        if outcome == "live":
            jobs["7.gadi-pbs"] = "failed"
            return "7.gadi-pbs"
        return None

    monkeypatch.setattr(g.campaign, "_pbs", scheduler)
    monkeypatch.setattr(g.campaign, "current_job", current_job)
    monkeypatch.setattr(recovery, "_states", states)
    opts = {"planner": planner, "sleep": lambda t: None}
    with pytest.raises(
        RuntimeError, match=r"no required output|failed PBS verification"
    ):
        recovery.recover(args, out, **opts)
    calls = len(state_calls)
    with pytest.raises(
        RuntimeError, match=r"no required output|failed PBS verification"
    ):
        recovery.recover(args, out, **opts)
    assert len(state_calls) == calls
    assert len(jobs) == 3
    args.action = "geometry-retry"
    driver._normalize_action(args)
    if outcome == "receipt":
        with pytest.raises(RuntimeError, match="failed with a receipt"):
            recovery.retry_geometry(args, out, **opts)
        assert len(jobs) == 3
        return
    assert recovery.retry_geometry(args, out, **opts) == (None, out)
    record = driver.read(out / "recovery_state.json")
    assert record["phase"] == "complete"
    assert set(record["retry_history"][0]["attempts"]) == {str(out / "failed")}
    assert record["finished"][str(out / "ready")]["job"] == "2.gadi-pbs"
    assert record["finished"][str(out / "failed")]["job"] == (
        "7.gadi-pbs" if outcome == "live" else "4.gadi-pbs"
    )
    assert len(jobs) == 4
    with pytest.raises(ValueError, match="only after"):
        recovery.retry_geometry(args, out, **opts)


def test_incomplete_control_only_blocks_live_training(tmp_path, monkeypatch):
    """A detached prior PBS job still owns training until the server confirms it ended."""
    args = SimpleNamespace(
        root=tmp_path, revision="new", study="s", work="w", runtime="r"
    )
    prior = _prior(args, "new")
    (prior / "trained.json").unlink()
    g._save(
        prior / "successor_jobs.json", {"standalone_parent": [{"job_id": "1.gadi-pbs"}]}
    )
    cfg = {"revision": "new", "study": "s", "work": "w", "runtime": "r"}
    out = tmp_path / "new" / "geometry-candidate"
    states = {"1.gadi-pbs": {"job_state": "R"}}
    monkeypatch.setattr(recovery, "_states", lambda ids: states)
    with pytest.raises(RuntimeError, match="still active"):
        geo.control_training(tmp_path, out, cfg)
    states["1.gadi-pbs"] = {"job_state": "F", "Exit_status": 1}
    assert not geo.control_training(tmp_path, out, cfg)
