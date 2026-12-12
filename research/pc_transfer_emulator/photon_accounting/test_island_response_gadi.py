"""Verify the isolated response trial and signed inventories under staged PBS."""

import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from . import island_distilled_gadi as g
from . import island_distilled_gadi_train as training
from . import island_geometry_gadi as geometry
from . import island_pbs_recovery as recovery
from . import island_pbs_submit as driver
from . import island_reference_pbs as refs
from . import island_response_gadi as response
from . import island_spatial_gadi as spatial
from . import island_trajectory_data as records


def _write(path, **values):
    path.parent.mkdir(exist_ok=True, parents=True)
    g._save(path, g.data.signed(values))


def _geometry_source(args, revision):
    source = args.root / revision / "geometry-candidate"
    train = source / "train"
    _write(
        train / "campaign.json",
        spatial=True,
        continuous=True,
        revision=revision,
        runtime=str(args.runtime),
        study=str(args.study),
        archive=str(args.work),
    )
    _write(train / "trained.json", model=str(train / "continuous.json"))
    cfg = {k: str(getattr(args, k)) for k in ("study", "work", "runtime", "previous")}
    cfg.update(
        geometry=True,
        continuous=True,
        spatial=True,
        multi_epoch=True,
        fine=str(args.path_root / g.REFERENCE),
        coarse=str(args.path_root / g.REFERENCE / "matched_d384"),
        revision=revision,
        trained=str(train),
    )
    _write(source / "campaign.json", **cfg)
    _write(
        source / "adopted.json",
        campaign_checksum=g.data.teacher._checksum(cfg),
        model_identity={"geometry": "a"},
    )
    (source / "geometry.json").touch()
    return source


@pytest.mark.parametrize("prior", [None, driver.GEOMETRY_REVISION])
def test_response_controller(tmp_path, monkeypatch, prior):
    """Score 206 pairs without dependency submissions or duplicate training."""
    args = SimpleNamespace(
        action="response-candidate",
        revision="new",
        root=tmp_path / "out",
        repo=tmp_path,
        forecast=[],
        study=tmp_path / "study",
        work=tmp_path / g.PARENT,
        runtime=tmp_path / "runtime",
        angular=tmp_path / "angular",
        previous=tmp_path / g.REFERENCE,
        path_root=tmp_path / "paths",
    )
    monkeypatch.delenv("PC_SUCCESSOR_FINE_PATH", raising=False)
    driver._normalize_action(args)
    out = driver._output(args)
    assert out == args.root / "new" / "response-candidate"
    source = _geometry_source(args, prior) if prior else None
    with pytest.raises(RuntimeError, match="bounded PBS controller"):
        driver.submit(args)
    monkeypatch.setattr(
        refs,
        "schedule_references",
        lambda *a, **kw: refs.ReferenceJobs([], [], [], {c: [] for c in g.cases()}, {}),
    )

    def train(trained, *a, **kw):
        assert prior is None
        assert trained == out / "train"
        assert kw["continuous"]

    monkeypatch.setattr(training, "submit", train)
    monkeypatch.setattr(
        g.campaign.subprocess, "check_output", lambda *a, **kw: "script"
    )
    jobs = {}
    cases = {g.case_id(c) for c in g.cases()}

    def submit(cmd, **kw):
        assert cmd[0] == "qsub"
        assert "-W" not in cmd
        task = kw["env"]["PC_DISTILLED_TASK"]
        assert task not in jobs.values()
        if task == "adopt":
            assert (
                cmd[cmd.index("-l") + 1]
                == "ncpus=8,mem=64GB,jobfs=8GB,walltime=24:00:00"
            )
        elif task == "report":
            assert cmd[cmd.index("-l") + 1].startswith("ncpus=1,mem=8GB,")
            assert all((out / "scores" / (case + ".json")).is_file() for case in cases)
        else:
            assert task in cases
            assert (
                cmd[cmd.index("-l") + 1]
                == "ncpus=8,mem=48GB,jobfs=8GB,walltime=24:00:00"
            )
            assert (out / "response.json").is_file()
        jid = f"{len(jobs) + 1}.gadi-pbs"
        jobs[jid] = task
        return SimpleNamespace(returncode=0, stdout=jid, stderr="")

    def states(ids):
        assert len(ids) <= 32
        cfg = g.data.read_result(out / "campaign.json")
        assert cfg["response"]
        assert cfg["trained"] == str((source or out) / "train")
        if prior:
            assert cfg["geometry_sha256"] == "a"
        methods, selected = g._report_methods(out, cfg, None)
        assert selected == response.NAME
        identity = dict.fromkeys(methods, "a")
        for jid in ids:
            task = jobs[jid]
            if task == "adopt":
                for name in (
                    "emulator",
                    "trajectory",
                    "continuous",
                    "geometry",
                    "response",
                ):
                    (out / (name + ".json")).touch()
                _write(
                    out / "adopted.json",
                    model_identity=identity,
                    campaign_checksum=g.data.teacher._checksum(cfg),
                )
            elif task == "report":
                _write(
                    out / "summary.json",
                    output=str(out),
                    complete=True,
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
    for _ in range(2):
        assert recovery.recover(args, out) == (None, out / "summary.json")
    assert set(jobs.values()) == cases | {"adopt", "report"}
    for action in ("response-status", "response-retry"):
        args.action = action
        driver._normalize_action(args)
        assert driver._output(args) == out
    with pytest.raises(ValueError, match="response-retry"):
        recovery.retry_geometry(args, out)
    if prior:
        stored = g.data.read_result(source / "adopted.json")
        stored["model_identity"]["geometry"] = "replaced"
        _write(source / "adopted.json", **stored)
        with pytest.raises(ValueError, match="Pinned geometry identity"):
            recovery.recover(args, out)


def test_response_worker_threads(tmp_path):
    """Run the PBS shell against an empty archive and inspect its worker environment."""
    script = Path(g.__file__).with_suffix(".pbs")
    worker = tmp_path / "check"
    worker.write_text(
        '#!/bin/bash\nif [[ $1 == -c ]]; then exit "${CHECK_IMPORT:-0}"; fi\n'
        'printf "%s %s %s %s" "$OPENBLAS_NUM_THREADS" "$MKL_NUM_THREADS" "$BLIS_NUM_THREADS" "$OMP_THREAD_LIMIT"\n'
    )
    worker.chmod(0o700)
    (tmp_path / "python_path.txt").write_text(str(worker))
    for filename in ("runtime.env", "native_source_path.txt", "compiler_path.txt"):
        (tmp_path / filename).touch()
    command = """
        module() { :; }
        git() {
            if [[ $3 == rev-parse ]]; then echo "$PBS_O_WORKDIR"
            else tar -cf - --files-from=/dev/null
            fi
        }
        source "$1"
    """
    case = g.case_id(next(g.cases()))
    for name, task, n, blas in (
        ("response-candidate", case, 8, 8),
        ("competition-candidate", case, 8, 8),
        ("competition-candidate", "adopt", 8, 8),
        ("competition-candidate", "report", 1, 1),
        ("response-candidate", "adopt", 8, 8),
        ("response-candidate", "report", 1, 1),
        ("geometry-candidate", case, 32, 1),
        ("geometry-candidate", "adopt", 8, 8),
        ("train", "standalone_transport", 32, 1),
    ):
        env = dict(
            os.environ,
            PBS_O_WORKDIR=str(tmp_path),
            PBS_JOBFS=str(tmp_path),
            PBS_NCPUS=str(n),
            PC_DISTILLED_TASK=task,
            PC_DISTILLED_RUNTIME=str(tmp_path),
            PC_DISTILLED_OUTPUT=str(tmp_path / name),
            PC_DISTILLED_REVISION="mock",
        )
        actual = subprocess.check_output(
            ["bash", "-c", command, "worker", script], env=env, text=True
        )
        assert actual == f"{blas} {blas} {blas} {n}"
        if name == "competition-candidate" and n == 8:
            env["CHECK_IMPORT"] = "1"
            minimal = subprocess.check_output(
                ["bash", "-c", command, "worker", script], env=env, text=True
            )
            assert minimal == "1 1 1 8"


def test_response_control_rejects_live_or_failed_geometry(tmp_path, monkeypatch):
    """Reject overlapping adoptions and receipts whose PBS job failed."""
    with (
        driver._controller_lock(tmp_path),
        pytest.raises(RuntimeError, match="controller"),
    ):
        response._check_adoption(tmp_path, False)
    state = tmp_path / "recovery_state.json"
    key = str(tmp_path / "adopt")
    state.write_text(
        json.dumps({"finished": {}, "active": {key: {"job": "8.gadi-pbs"}}})
    )
    job = {"job_state": "R"}
    monkeypatch.setattr(recovery, "_states", lambda ids: {ids[0]: job})
    with pytest.raises(RuntimeError, match="adoption is still active"):
        response._check_adoption(tmp_path, False)
    job.update(job_state="F", Exit_status=1)
    with pytest.raises(RuntimeError, match="Unverified"):
        response._check_adoption(tmp_path, True)
    response._check_adoption(tmp_path, False)
    job.update(Exit_status=0)
    response._check_adoption(tmp_path, True)
    state.write_text(
        json.dumps({"active": {}, "finished": {key: {"outcome": "state F, exit 1"}}})
    )
    with pytest.raises(RuntimeError, match="Unverified"):
        response._check_adoption(tmp_path, True)


def _native_rows(folder, monkeypatch):
    """Write real signed mini trajectories with float32 sources and float64 gas."""
    rng = np.random.default_rng(217369)
    cfg = training.design(
        folder, folder / "study", folder / "archive", "r", folder / "runtime"
    )
    cfg.update(
        continuous=True, spatial=True, anchor_epochs=list(training.ANCHOR_EPOCHS)
    )
    _write(folder / "campaign.json", **cfg)
    fields = {}
    epochs = (6.5, *training.ANCHOR_EPOCHS)
    for i, z in enumerate(epochs):
        for seed in training.ANCHOR_SEEDS if i else spatial.FIT_SEEDS:
            for arm in g.data.ARMS:
                c = rng.uniform(0.8, 1.2, (8,) * 3)
                s = (rng.uniform(0.04, 0.9, c.shape) * c).astype("<f4")
                stamp = f"{seed}/{arm}/{z}"
                fields[seed, z, arm] = {"s": s, "c": c}, stamp, str(seed)
                if i:
                    path = (
                        folder
                        / "labels"
                        / "r"
                        / "anchors"
                        / "matched_history"
                        / "native"
                        / f"fid_{arm}"
                        / f"seed{seed}"
                        / f"z{z:g}"
                    )
                    path.mkdir(exist_ok=True, parents=True)
                    (path / "native.npz").touch()
                    continue
                stages = np.array([0, *spatial.STAGES])
                xhi = 1 - (stages[:, None, None, None] / 32) * s / c
                dest, receipt = spatial.paths(folder, seed, arm)
                dest.parent.mkdir(exist_ok=True, parents=True)
                g.data.teacher.archive(
                    dest,
                    seed=seed,
                    arm=arm,
                    s=s,
                    c=c,
                    doses=32,
                    directions=1536,
                    periods=8,
                    redshift=z,
                    box_len=256.0,
                    stages=stages,
                    xhi_stages=xhi,
                    unabsorbed_per_H=np.zeros(len(stages)),
                    native_sha256=stamp,
                    ic_sha256=str(seed),
                )
                _write(receipt, sha256=records._file_digest(dest))

    def inputs(root, work, seed, z, arm, **kw):
        return fields[seed, z, arm]

    def label(root, work, seed, z, arm, order, arrays, sha, ic):
        return 1 - arrays["s"] / arrays["c"], 0.0

    def prefixes(work, seed, arm, s, c, sha, ic, **kw):
        return [(k, 1 - (k / 32) * s.astype(float) / c, 0.0) for k in (24, 28, 30, 31)]

    monkeypatch.setattr(g.data, "inputs", inputs)
    monkeypatch.setattr(g.data, "reference", label)
    monkeypatch.setattr(g.data, "training_prefixes", prefixes)
    cases = [
        {
            **{
                k: r[k]
                for k in (
                    "seed",
                    "arm",
                    "ic",
                    "native_sha",
                    "doses",
                    "redshift",
                    "unabsorbed_per_H",
                )
            },
            "xhi_sha256": g.data.teacher._digest(r["xhi"]),
        }
        for r in training._candidate_rows(cfg)
    ]
    return {"parent": {"training": {"cases": cases}}}


def test_response_samples_are_exact_and_split(tmp_path, monkeypatch):
    """Keep older 38 inventory labels, add 12 early ones and avoid double counting."""
    base = _native_rows(tmp_path, monkeypatch)
    rows = list(response.samples(tmp_path, base))
    assert len(rows) == 50
    assert sum(r["parent_sample"] for r in rows) == 38
    assert {r["doses"] for r in rows if not r["parent_sample"]} == {8, 16}
    assert all(r["directions"] == 1536 and r["s"].dtype == np.float32 for r in rows)
    assert {r["seed"] for r in rows} == set(spatial.FIT_SEEDS)
    assert len({response._key(r) for r in rows}) == len(rows)
    base["parent"]["training"]["cases"][0]["xhi_sha256"] = "altered"
    with pytest.raises(ValueError, match="frozen geometry training"):
        list(response.samples(tmp_path, base))


def test_response_adoption_and_sweep(tmp_path, monkeypatch):
    """Read a frozen geometry, fit on signed labels, then serve the same pure model."""
    from . import island_distilled_field as field
    from . import island_latent_trajectory as api

    trained = tmp_path / "train"
    prior = _native_rows(trained, monkeypatch)
    rows = list(response._parent_rows(trained, prior))
    fit = field.fit
    monkeypatch.setattr(field, "fit", lambda it, **kw: fit(it, steps=2, **kw))
    g.fit(
        tmp_path,
        tmp_path,
        tmp_path,
        extra=None,
        sample_factory=lambda: iter(rows),
        training_seeds=spatial.FIT_SEEDS,
    )
    payload = {
        "schema": api.SCHEMA,
        "decoder": "ordered-dose-v1",
        "continuous": True,
        "parent": spatial.cnn.load(tmp_path / "emulator.json"),
        "training_seeds": sorted(spatial.FIT_SEEDS),
        "spectral_initial_conditions": ["calibration"],
        "spectral_training_seeds": sorted(spatial.SPECTRAL_SEEDS),
    }
    control = {**payload, "sha256": spatial.cnn._digest(payload)}
    api.save(tmp_path / "continuous.json", control)
    geometry.fit(tmp_path, trained)
    frozen = geometry.identity(tmp_path, control)
    output = tmp_path / "response-candidate"
    api.save(output / "continuous.json", control)
    cfg = {
        "trained": str(trained),
        "geometry_sha256": frozen,
        "geometry_source": str(tmp_path),
    }
    response.fit(output, cfg)
    sha = response.identity(output, frozen, control)
    choices = response.selection(output, sha)
    assert choices["front_rule"]
    head = api.load(output / "response.json")["geometry"]
    assert choices["aperture_accepted"] == ("aperture" in head)
    assert choices["inventory_accepted"] == ("crossfit" in head["response_inventory"])
    with pytest.raises(ValueError, match="before adoption"):
        response.selection(output, "wrong")
    assert geometry.identity(output, control) == frozen
    assert geometry.identity(tmp_path, control) == frozen
    with pytest.raises(ValueError, match="different geometry"):
        response.identity(output, "replaced", control)
    kwargs = {"redshift": g.data.LATE, "box_len": 256.0, "periods": 8}
    forecast = g._spatial_predictors(
        output,
        {response.NAME: sha},
        kwargs,
        ("history",),
        {"initial_density_sha256": "independent"},
    )[response.NAME]
    rng = np.random.default_rng(90191)
    c = rng.uniform(0.8, 1.2, (8,) * 3)
    s = c * rng.uniform(0.05, 0.8, c.shape)
    (pred, audit), metrics = forecast.sweep(s, c)
    np.testing.assert_allclose(forecast(s, c)[0], pred, atol=1e-12, rtol=0)
    assert metrics["response"]["pass"]
    assert abs(audit["relative_photon_residual"]) < 1e-12
    np.savez(output / "native.npz", s=s, c=c)
    spatial.main(
        [
            "--model",
            str(output / "response.json"),
            "--input",
            str(output / "native.npz"),
            "--output",
            str(output / "forecast.npz"),
            "--redshift",
            str(g.data.LATE),
            "--box-len",
            "256",
        ]
    )
    with np.load(output / "forecast.npz", allow_pickle=False) as f:
        np.testing.assert_allclose(f["xHI"], pred, atol=1e-12, rtol=0)
        diagnostics = json.loads(str(f["diagnostics"]))
        assert diagnostics["model_sha256"] == sha
        assert diagnostics["field_name"] == response.NAME


def test_response_selection_and_pairing(tmp_path, monkeypatch, capsys):
    """Apply every gate to response and preserve both earlier models in the report."""
    tmp_path = tmp_path / "response-candidate"
    cfg = {
        "spatial": True,
        "continuous": True,
        "multi_epoch": False,
        "geometry": True,
        "response": True,
    }
    _write(tmp_path / "campaign.json", **cfg)
    cases = [
        (group, seed, arm, 6.5, 8)
        for group, seed in (("primary", 17), ("validation", 23))
        for arm in g.data.ARMS
    ]
    monkeypatch.setattr(g, "cases", lambda full=True: iter(cases))
    methods, _ = g._report_methods(tmp_path, cfg, None)
    with pytest.raises(ValueError, match="Incomplete response"):
        g.report(tmp_path, dict.fromkeys(methods[:-1], "h"), write=False)
    identity = dict.fromkeys(methods, "h")
    heads = {
        "front_rule": True,
        "aperture_accepted": False,
        "aperture_fallback": "geometry with front rule",
        "aperture_reason": "no joint improvement across folds",
        "inventory_accepted": True,
        "inventory_groups": {"a": {"accepted": True}, "b": {"accepted": False}},
        "inventory_fallback": "parent inventory",
    }
    _write(
        tmp_path / "adopted.json",
        response_heads=heads,
        model_identity=identity,
        campaign_checksum=g.data.teacher._checksum(cfg),
    )
    c = np.ones((8,) * 3)
    s = np.zeros_like(c)
    s[:4] = 0.34

    def predict(src, capacity):
        return 1 - src / capacity, {
            "predicted_unabsorbed": 0.0,
            "relative_photon_residual": 0.0,
        }

    for i, case in enumerate(cases):
        x = predict(s, c)[0]
        row = g.score_case(
            case, dict.fromkeys(methods, predict), (s, c, x, x, 0.0, {}, {})
        )
        if i < 2:
            row["methods"][(geometry.NAME, response.NAME)[i]]["gates"]["reserve"] = (
                False
            )
            if case[2] == "rising":
                row["methods"][response.NAME]["mean_xhi"] += 0.02
        elif i == 2:
            trial = row["methods"][response.NAME]
            trial["gates"].update(reserve=False, objects=False)
            trial["islands"]["false_islands"] += 1
        _write(
            tmp_path / "scores" / (g.case_id(case) + ".json"), identity=identity, **row
        )
    result = g.report(tmp_path, identity, write=True)
    assert result["selected"] == response.NAME
    assert result["response_heads"] == heads
    assert result["response_vs_geometry"]["reserve"] == {
        "gained": 1,
        "lost": 2,
        "unchanged": 1,
    }
    assert result["geometry_vs_continuous"]["reserve"]["lost"] == 1
    deltas = result["response_minus_geometry_by_cohort"]
    assert deltas["primary"]["slope_pairs"] == 1
    assert deltas["primary"]["delta"]["volume_slope_passed"] == -1
    assert deltas["primary"]["delta"]["reserve_passed"] == 0
    assert deltas["validation"]["delta"]["false_islands"] == 1
    assert deltas["validation"]["delta"]["reserve_passed"] == -1
    driver.status(tmp_path, False)
    status = capsys.readouterr().out
    assert "inventory accepted for 1/2" in status
    assert "Aperture fallback to geometry with front rule" in status
    assert "response minus geometry" in status
    assert "volume_slope=-1" in status
    assert not result["full_release_passed"]
