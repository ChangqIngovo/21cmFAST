"""Exercise the Gadi login entry point without a scheduler or simulation runtime."""

import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

PACKAGE = Path("research/pc_transfer_emulator/photon_accounting")
HERE = Path(__file__).resolve().parent


@pytest.fixture(scope="module")
def checkout(tmp_path_factory):
    """Commit the launcher and its helpers so PBS reads a pinned revision."""
    repo = tmp_path_factory.mktemp("pbs-checkout")
    shutil.copytree(
        HERE.parents[1],
        repo / "research",
        ignore=shutil.ignore_patterns("__pycache__", "*.pyc", "test_*.py"),
    )
    for args in (
        ["init", "-q"],
        ["add", "research"],
        [
            "-c",
            "user.name=Test",
            "-c",
            "user.email=test@example.invalid",
            "-c",
            "commit.gpgsign=false",
            "commit",
            "-qm",
            "PBS fixture",
        ],
    ):
        subprocess.run(["git", "-C", repo, *args], check=True)
    return repo


@pytest.fixture
def batch(tmp_path, checkout, monkeypatch):  # noqa: PLR0206
    """Record each qsub request and keep all issued job IDs queued in qstat."""
    fake = tmp_path / "bin"
    fake.mkdir()
    log = tmp_path / "qsub.jsonl"

    def executable(name, script):
        dest = fake / name
        dest.write_text(script)
        dest.chmod(0o755)

    executable(
        "qsub",
        f"#!{sys.executable}\n"
        "import json, os, sys\nfrom pathlib import Path\n"
        "path = Path(os.environ['PBS_TEST_LOG'])\n"
        "if os.getenv('PBS_TEST_REJECT'): sys.exit('qsub: rejected by test scheduler')\n"
        "i = len(path.read_text().splitlines()) if path.exists() else 0\n"
        "job = f'{1000 + i}.test-pbs'\n"
        "row = dict(id=job, args=sys.argv[1:], cwd=os.getcwd(), stdin=sys.stdin.read(),\n"
        "           env={k:v for k,v in os.environ.items() if k.startswith('PC_')})\n"
        "with path.open('a') as stream: print(json.dumps(row), file=stream)\n"
        "print(job)\n",
    )
    executable(
        "qstat",
        '#!/bin/sh\nprintf "Job Id: %s\\n    job_state = Q\\n" "$@"\n',
    )
    executable("qselect", "#!/bin/sh\nexit 0\n")
    monkeypatch.setenv("PATH", str(fake) + os.pathsep + os.environ["PATH"])
    monkeypatch.setenv("PBS_TEST_LOG", str(log))
    for key in ("PBS_JOBID", "PBS_JOBFS", "PBS_NCPUS", "PBS_O_WORKDIR"):
        monkeypatch.delenv(key, raising=False)
    for key in (
        "PC_DISTILLED_ROOT",
        "PC_DISTILLED_RUNTIME",
        "PC_ISLAND_STUDY",
        "PC_ISLAND_ANGULAR",
        "PC_ISLAND_V3_ROOT",
        "PC_ISLAND_CHECKOUT_ROOT",
        "PC_ISLAND_SUCCESSOR_ROOT",
    ):
        monkeypatch.setenv(key, str(tmp_path / key.lower()))
    runtime = Path(os.environ["PC_DISTILLED_RUNTIME"])
    runtime.mkdir()
    runtime_script = fake / "model-runtime"
    runtime_script.write_text(
        "#!/bin/sh\n"
        'if [ "$1" = "-m" ] && [ "$2" = '
        '"research.pc_transfer_emulator.photon_accounting.island_pbs_submit" ]; then\n'
        f'    exec "{sys.executable}" "$@"\n'
        'fi\necho "Simulation runtime invoked on login node" >&2\nexit 93\n'
    )
    executable("module", "#!/bin/sh\nexit 0\n")
    runtime_script.chmod(0o755)
    (runtime / "python_path.txt").write_text(str(runtime_script))
    (runtime / "runtime.env").write_text("PC_MODULES=()\n")
    (runtime / "native_source_path.txt").write_text(str(runtime))
    (runtime / "compiler_path.txt").write_text("c++\n")

    def run(*args):
        return subprocess.run(
            ["bash", checkout / PACKAGE / "run_distilled_gadi.sh", *args],
            cwd=tmp_path,
            check=False,
            stdin=subprocess.DEVNULL,
            capture_output=True,
            text=True,
            timeout=12,
        )

    def jobs():
        return (
            [json.loads(line) for line in log.read_text().splitlines()]
            if log.exists()
            else []
        )

    return run, jobs


def test_training_submission_reuses_active_jobs(batch):
    """Submit a missing fit, and return the existing IDs on a second submission."""
    run, jobs = batch
    first = run("train-spatial")
    assert first.returncode == 0, first.stdout + first.stderr
    queued = jobs()
    assert queued
    assert queued[-1]["id"] in first.stdout
    assert queued[-1]["env"]["PC_DISTILLED_TASK"] == "standalone_fit"
    assert any("depend=afterok:" in arg for arg in queued[-1]["args"])
    again = run("train-spatial")
    assert again.returncode == 0, again.stdout + again.stderr
    assert jobs() == queued
    assert queued[-1]["id"] in again.stdout


def test_prediction_queues_without_opening_native_arrays(batch, tmp_path, monkeypatch):
    """A login-shell prediction must leave the model, input and output to its worker."""
    run, jobs = batch
    native = tmp_path / "native input.npz"
    weights = tmp_path / "weights.json"
    native.write_bytes(b"native payload should be opened by the PBS worker")
    weights.write_bytes(b"weights should be opened by the PBS worker")
    monkeypatch.setenv("PC_DISTILLED_MODEL", str(weights))
    result = run(
        "spatial-predict", native.name, "forecast output.npz", "6.5", "256", "8"
    )
    assert result.returncode == 0, result.stdout + result.stderr
    (job,) = jobs()
    assert job["id"] in result.stdout
    assert job["env"]["PC_DISTILLED_TASK"] == "predict"
    assert job["stdin"] == (HERE / "island_distilled_gadi.pbs").read_text()
    assert any("ncpus=1," in arg for arg in job["args"])
    manifest = Path(job["env"]["PC_DISTILLED_OUTPUT"]) / "request.json"
    request = json.loads(manifest.read_text())["request"]
    assert request["input"] == str(native)
    assert request["output"] == str(tmp_path / "forecast output.npz")
    assert request["model"] == str(weights)
    assert not (tmp_path / "forecast output.npz").exists()


def test_empty_status_does_not_submit(batch):
    """Report empty campaign state without reserving any compute resources."""
    run, jobs = batch
    for action in (
        "spatial-status",
        "spatial-train-status",
        "spatial-candidate-status",
    ):
        result = run(action)
        assert result.returncode == 0, result.stdout + result.stderr
        if action == "spatial-candidate-status":
            assert "/spatial-candidate" in result.stdout
    assert not jobs()


def test_submission_failure_can_be_retried(batch, monkeypatch):
    """Allow a retry after the scheduler rejects job creation."""
    run, jobs = batch
    monkeypatch.setenv("PBS_TEST_REJECT", "1")
    result = run("train-spatial")
    assert result.returncode != 0
    assert not jobs()
    monkeypatch.delenv("PBS_TEST_REJECT")
    retry = run("train-spatial")
    assert retry.returncode == 0, retry.stdout + retry.stderr
    assert jobs()[-1]["id"] in retry.stdout


def test_status_checks_expected_score_files(tmp_path, capsys):
    """An unrelated file cannot stand in for a missing registered score."""
    from . import island_pbs_submit as driver

    scores = tmp_path / "scores"
    scores.mkdir()
    pair = {"cohort": "history", "seed": 123, "z": 6.5, "periods": 8}
    (tmp_path / "summary.json").write_text(
        json.dumps({"complete": True, "expected": 2, "completed": 2, "slopes": [pair]})
    )
    (scores / "unrelated.json").touch()
    (scores / "history_123_falling_z6.5_p8.json").touch()
    (tmp_path / "successor_jobs.json").write_text(
        json.dumps({"report": [{"name": "attempt"}]})
    )
    driver.status(tmp_path, False)
    message = capsys.readouterr().out
    assert "1/2" in message
    assert "unconfirmed" in message
    assert "Scored 2/2" not in message
    (scores / "history_123_rising_z6.5_p8.json").touch()
    driver.status(tmp_path, False)
    assert "Scored 2/2" in capsys.readouterr().out
