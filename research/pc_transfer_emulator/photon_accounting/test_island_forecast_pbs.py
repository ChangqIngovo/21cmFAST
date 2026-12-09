"""Check scheduling, compute-node inference and cache invalidation for native NPZs."""

from pathlib import Path

import pytest

from . import island_forecast_pbs as forecast


def test_forecast_queue_and_reuse(tmp_path, monkeypatch):
    """Run only in the worker and invalidate receipts when either native file changes."""
    calls = []
    model, native, dest = (
        tmp_path / n for n in ("model.json", "source.npz", "out.npz")
    )
    native.write_bytes(b"source-A")

    def launch(repo, revision, owner, task, script, env, deps, *, resources):
        calls.append((owner, task, script, env, deps, resources))
        return "42.gadi-pbs"

    def predict(args):
        options = dict(zip(args[::2], args[1::2], strict=True))
        assert float(options["--redshift"]) == 6.5
        assert float(options["--box-len"]) == 256
        Path(options["--output"]).write_bytes(Path(options["--input"]).read_bytes())

    monkeypatch.setattr(forecast.campaign, "_launch", launch)
    monkeypatch.setattr(forecast.spatial, "main", predict)
    args = (tmp_path, "revision", tmp_path, tmp_path, model, native, dest, 6.5, 256, 8)
    assert forecast.submit_prediction(*args, deps=["41.gadi-pbs"]) == "42.gadi-pbs"
    assert not dest.exists()
    owner, task, script, env, deps, resources = calls[0]
    assert task == env["PC_DISTILLED_TASK"] == "predict"
    assert script.endswith("island_distilled_gadi.pbs")
    assert env["PC_DISTILLED_OUTPUT"] == str(owner)
    assert deps == ("41.gadi-pbs",)
    assert "ncpus=1,mem=8GB" in resources

    model.write_text("trained")
    forecast.worker(owner)
    assert dest.read_bytes() == b"source-A"
    assert forecast.submit_prediction(*args) is None
    dest.unlink()
    assert forecast.submit_prediction(*args) == "42.gadi-pbs"
    forecast.worker(owner)
    assert dest.read_bytes() == b"source-A"

    native.write_bytes(b"new native input")
    assert forecast.submit_prediction(*args) == "42.gadi-pbs"
    forecast.worker(owner)
    assert dest.read_bytes() == b"new native input"
    model.write_text("new weights")
    assert forecast.submit_prediction(*args) == "42.gadi-pbs"
    native.write_bytes(b"changed after submission")
    with pytest.raises(ValueError, match="changed since"):
        forecast.worker(owner)
    assert dest.read_bytes() == b"new native input"


def test_inputs_protected_and_active_request_preserved(tmp_path, monkeypatch):
    """Protect source files and preserve the geometry of an active job."""
    model, native, dest = (tmp_path / n for n in ("model", "in", "out"))
    for p in (model, native):
        p.write_text("one")
    before = (tmp_path, "rev", tmp_path, tmp_path, model, native)
    for alias in (model, native):
        with pytest.raises(ValueError, match="overwrite"):
            forecast.submit_prediction(*before, alias, 6.5, 256, 8)
    owners = []

    def launch(repo, revision, owner, *args, **kwargs):
        owners.append(owner)
        forecast.campaign._save(
            owner / "successor_jobs.json", {"predict": [{"job_id": "42.server"}]}
        )
        return "42.server"

    monkeypatch.setattr(forecast.campaign, "_launch", launch)
    monkeypatch.setattr(forecast.campaign, "current_job", lambda r: r["job_id"])
    assert forecast.submit_prediction(*before, dest, 6.5, 256, 8) == "42.server"
    with pytest.raises(ValueError, match="different active request"):
        forecast.submit_prediction(*before, dest, 7.0, 256, 8)
    assert (
        forecast.data.read_result(owners[0] / "request.json")["request"]["redshift"]
        == 6.5
    )
