"""Regression tests for the paired spatial trial and its controller."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from . import island_distilled_gadi as g
from . import island_distilled_gadi_train as train
from . import island_pbs_recovery as recovery
from . import island_pbs_submit as driver
from . import island_reference_pbs as refs
from . import island_spatial_gadi as spatial


def _write(path, **data):
    path.parent.mkdir(parents=True, exist_ok=True)
    g._save(path, g.data.signed(data))


@pytest.mark.parametrize("bad_exit", [False, True])
def test_controller_from_shared_references_to_full_report(
    tmp_path, monkeypatch, bad_exit
):
    """Run the production scheduler through all 206 fields without afterok or cancellation."""
    args = SimpleNamespace(
        action="spatial-candidate",
        revision="new",
        root=tmp_path / "out",
        forecast=[],
        repo=tmp_path / "repo",
        runtime=tmp_path / "runtime",
        angular=tmp_path / "angular",
        study=tmp_path / "study",
        work=tmp_path / g.PARENT,
        previous=tmp_path / g.REFERENCE,
        path_root=tmp_path / "paths",
    )
    monkeypatch.delenv("PC_SPATIAL_EXTRA_EPOCHS", raising=False)
    monkeypatch.delenv("PC_SUCCESSOR_FINE_PATH", raising=False)
    output = driver._output(args)
    assert output == args.root / args.revision / "spatial-candidate"
    with pytest.raises(RuntimeError, match="bounded PBS controller"):
        driver.submit(args)
    monkeypatch.setattr(
        refs,
        "schedule_references",
        lambda *a, **kw: refs.ReferenceJobs(
            [],
            [],
            [],
            {c: [] for c in g.cases()},
            {(s, a): [] for s in g.data.SPLITS["train"] for a in g.data.ARMS},
        ),
    )
    monkeypatch.setattr(
        g.campaign.subprocess, "check_output", lambda *a, **kw: "worker"
    )
    issued = {}
    trained = output / "train"
    identity = dict.fromkeys((*g.METHODS, spatial.PRIMARY, spatial.CANDIDATE), "hash")
    fields = {g.case_id(c) for c in g.cases()}

    def scheduler(cmd, **options):
        assert cmd[0] == "qsub"
        assert "-W" not in cmd
        assert not any("depend=" in item for item in cmd)
        env = options["env"]
        task = env["PC_DISTILLED_TASK"]
        assert task not in issued.values()
        assert env["PC_DISTILLED_REVISION"] == args.revision
        if task.startswith("standalone_"):
            assert Path(env["PC_DISTILLED_OUTPUT"]) == trained
            tasks = train._jobs(g.data.read_result(trained / "campaign.json"), trained)
            assert all(tasks[k][0].is_file() for k in tasks[task][1])
        elif task == "adopt":
            assert (trained / "trained.json").is_file()
        elif task == "report":
            assert all(
                (output / "scores" / (name + ".json")).is_file() for name in fields
            )
        else:
            assert task in fields
            assert (output / "adopted.json").is_file()
        jid = f"{len(issued) + 1}.gadi-pbs"
        issued[jid] = task
        return SimpleNamespace(returncode=0, stdout=jid, stderr="")

    def finished(ids):
        assert len(ids) <= recovery.MAX_WORKERS
        cfg = g.data.read_result(trained / "campaign.json")
        assert tuple(cfg["anchor_epochs"]) == train.ANCHOR_EPOCHS
        tasks = train._jobs(cfg, trained)
        states = {}
        for jid in ids:
            task = issued[jid]
            if task == "standalone_fit":
                weights, example = (
                    trained / "continuous.json",
                    trained / "example_xHI.npz",
                )
                weights.touch()
                example.touch()
                _write(tasks[task][0], model=str(weights), example_output=str(example))
            elif task.startswith("standalone_"):
                _write(tasks[task][0], task=task)
            elif task == "adopt":
                for name in ("emulator", spatial.PRIMARY, spatial.CANDIDATE):
                    (output / (name + ".json")).touch()
                cfg = g.data.read_result(output / "campaign.json")
                assert cfg["continuous"]
                _write(
                    output / "adopted.json",
                    model_identity=identity,
                    campaign_checksum=g.data.teacher._checksum(cfg),
                )
            elif task == "report":
                _write(
                    output / "summary.json",
                    complete=True,
                    expected=206,
                    completed=206,
                    model_identity=identity,
                    output=str(output),
                    missing=[],
                    full_release_passed=False,
                )
            else:
                _write(output / "scores" / (task + ".json"), identity=identity)
            states[jid] = {"job_state": "F", "Exit_status": 1 if bad_exit else 0}
        return states

    monkeypatch.setattr(g.campaign, "_pbs", scheduler)
    monkeypatch.setattr(recovery, "_states", finished)
    if bad_exit:
        for _ in range(2):
            with pytest.raises(RuntimeError, match="failed PBS verification"):
                recovery.recover(args, output)
        assert "standalone_fit" not in issued.values()
        assert set(issued.values()).isdisjoint(fields)
        return
    for _ in range(2):
        assert recovery.recover(args, output) == (None, output / "summary.json")
    assert fields <= set(issued.values())
    assert sum(name.startswith("standalone_anchor_") for name in issued.values()) == 8
    assert sum(name.startswith("standalone_series_") for name in issued.values()) == 6
    assert issued[list(issued)[-1]] == "report"
    assert spatial.methods(output) == ("trajectory", "continuous")
    assert spatial.selected(output) == "continuous"
    (output / "continuous.json").unlink()
    assert not spatial.ready(output, True)
    assert not (output.parent / "spatial").exists()


def test_anchors_reuse_only_matching_training_ics(tmp_path, monkeypatch):
    """A reused CNN keeps its weights while both methods share the refitted inventory."""
    cfg = train.design(
        tmp_path, tmp_path / "study", tmp_path / "work", "new", tmp_path / "runtime"
    )
    prior = tmp_path / "old"
    _write(prior / "campaign.json", **cfg, spatial=True)
    c = np.ones((6,) * 3)
    rows = [
        {
            "s": c * 0.8,
            "c": c,
            "xhi": c * 0.2,
            "seed": s,
            "arm": a,
            "unabsorbed_per_H": 0.0,
            "redshift": 6.5,
            "native_sha": f"{s}-{a}",
            "ic": str(s),
            "doses": 32,
            "box_len": 256.0,
            "periods": 8,
        }
        for s in spatial.FIT_SEEDS
        for a in g.data.ARMS
    ]
    metadata = [
        {
            k: v
            for k, v in row.items()
            if k not in ("s", "c", "xhi", "periods", "box_len")
        }
        | {"xhi_sha256": g.data.teacher._digest(row["xhi"])}
        for row in rows
    ]
    parent = train.model.package_model(
        {"training_seeds": list(spatial.FIT_SEEDS)},
        {},
        training={
            "direction_count": 1536,
            "seeds": list(spatial.FIT_SEEDS),
            "cases": metadata,
        },
    )
    train.model.save(prior / "emulator.json", parent)
    train._reuse_training(cfg, prior, True)
    monkeypatch.setenv("PC_SPATIAL_EXTRA_EPOCHS", "1")
    train._register_anchors(cfg)
    assert tuple(cfg["anchor_epochs"]) == train.ANCHOR_EPOCHS
    monkeypatch.setattr(train, "_samples", lambda *a, **kw: iter(rows))
    monkeypatch.setattr(
        g.data,
        "inputs",
        lambda study, work, seed, z, arm, **kw: (
            {"s": c * 1.05, "c": c},
            f"{seed}:{z}:{arm}",
            str(seed),
        ),
    )
    monkeypatch.setattr(g.data, "reference", lambda *args: (c * 0, c.size * 0.05))
    train._candidate_parent(tmp_path, cfg)
    model = train.model.load(tmp_path / "emulator.json")
    assert model["field"] == parent["field"]
    assert model["training"]["reused_parent_sha256"] == parent["sha256"]
    assert len(model["inventory"]["completed_energy_per_H"]) == 2
    assert len(model["training"]["cases"]) == len(rows) + 8
    assert train.model.load(prior / "emulator.json") == parent
    rows[0]["ic"] = "different"
    with pytest.raises(ValueError, match="initial density"):
        list(train._candidate_rows(cfg))


def test_paired_checkpoints_train_and_adopt_the_same_parent(tmp_path, monkeypatch):
    """Fit both new PBS tasks and authenticate the exported candidate and its IC split."""
    from . import island_distilled_field as field
    from . import island_latent_trajectory as trajectory

    output = tmp_path / "train"
    cfg = train.design(
        output, tmp_path / "study", tmp_path / "archive", "r", tmp_path / "runtime"
    )
    cfg.update(spatial=True, continuous=True, anchor_epochs=list(train.ANCHOR_EPOCHS))
    _write(output / "campaign.json", **cfg)
    _write(tmp_path / "campaign.json", spatial=True, continuous=True)
    rng = np.random.default_rng(102)
    rows = []
    for row in cfg["cases"]:
        c = rng.uniform(0.8, 1.2, (8,) * 3)
        s = c * rng.uniform(0.0, 0.85, c.shape)
        rows.append(
            {
                **row,
                "s": s,
                "c": c,
                "xhi": 1 - s / c,
                "redshift": 6.5,
                "box_len": 256.0,
                "periods": 8,
                "doses": 32,
                "unabsorbed_per_H": 0.0,
                "ic": str(row["seed"]),
                "native_sha": str(len(rows)),
            }
        )
    a = rows[0]
    native = train._matched(Path(a["source"]), a["seed"], a["arm"]) / "native.npz"
    native.parent.mkdir(parents=True)
    np.savez(native, s=a["s"], c=a["c"])

    def stream(seeds):
        return (r for r in rows if r["seed"] in seeds)

    monkeypatch.setattr(train, "_candidate_rows", lambda cfg: stream(spatial.FIT_SEEDS))
    monkeypatch.setattr(
        train, "_samples", lambda cfg, seeds, nominal_only: stream(seeds)
    )
    monkeypatch.setattr(
        spatial, "trajectories", lambda output: stream(spatial.FIT_SEEDS)
    )
    cnn, fit = field.fit, trajectory.fit
    monkeypatch.setattr(field, "fit", lambda x, **kw: cnn(x, steps=2, **kw))
    monkeypatch.setattr(
        trajectory,
        "fit",
        lambda model, examples, epochs, **kw: fit(model, examples, epochs=1, **kw),
    )
    for name in ("parent", spatial.PRIMARY, spatial.CANDIDATE, "fit"):
        train.worker(output, "standalone_" + name, 1)
    assert train._done(output)
    spatial.adopt(tmp_path, output, revision="r")
    assert spatial.ready(tmp_path, True)
    parent = train.model.load(tmp_path / "emulator.json")
    trial = trajectory.load(tmp_path / "continuous.json")
    legacy = trajectory.load(tmp_path / "trajectory.json")
    assert trial["continuous"]
    assert not legacy.get("continuous")
    assert trial["parent"] == legacy["parent"] == parent
    assert trial["spectral_initial_conditions"] == [str(spatial.SPECTRAL_SEEDS[0])]
    assert g.data.read_result(output / "trained.json")["sha256"] == trial["sha256"]
