"""Verify priority study dispatch, frozen parents and single-job submission."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from . import island_static_gadi as driver
from .test_island_topology_gadi import _parents


def test_priority_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """Keep the priority study isolated from topology with the same input campaigns."""
    plan, ordered, refined, topology = _parents(tmp_path, monkeypatch)
    script = Path(__file__).with_name("run_static_gadi.sh").read_text()
    monkeypatch.delenv("PC_STATIC_PRIORITY_ROOT", raising=False)
    monkeypatch.setattr(
        driver.subprocess,
        "check_output",
        lambda cmd, **kw: script if cmd[1] == "show" else "new",
    )
    work = tmp_path / "pc_static_priority_L256_8L_v1/new"

    def invoke(action: str) -> dict:
        monkeypatch.setattr(driver.sys, "argv", ["driver", action])
        driver.main()
        return json.loads(capsys.readouterr().out)

    assert invoke("status-priority") == {"directory": str(work)}
    expected = {**plan, "ordered_cache": str(ordered), "refine_cache": str(refined)}
    assert invoke("plan-topology") == expected
    assert invoke("plan-priority") == {**expected, "priority": True}
    assert not work.exists()
    jobs = []

    def submit(cmd: list, **kwargs: object) -> SimpleNamespace:
        assert cmd[:3] == ["qsub", "-m", "n"]
        assert "walltime=04:00:00" in cmd
        assert not any("depend" in option for option in cmd)
        assert kwargs["input"] == script
        assert "-priority" in script
        assert "ncpus=32,mem=64GB" in script
        assert kwargs["env"]["PC_STATIC_WORK"] == str(work)
        jobs.append(cmd)
        return SimpleNamespace(returncode=0, stdout="12345.gadi-pbs")

    monkeypatch.setattr(driver, "_pbs", submit)
    monkeypatch.setattr(driver, "current_job", lambda job: job["job_id"])
    assert invoke("submit-priority")["directory"] == str(work)
    invoke("submit-priority")
    assert len(jobs) == 1
    assert not topology.exists()

    def run(
        output: Path, cases: list, *, cache: Path, refined: Path, threads: int
    ) -> None:
        assert output == work
        assert cases == plan["cases"]
        assert cache == ordered
        assert refined == Path(expected["refine_cache"])
        assert threads == 32
        driver._save(output / "summary.json", {"complete": True})

    monkeypatch.setenv("PBS_JOBID", "mock")
    monkeypatch.setenv("PBS_NCPUS", "32")
    monkeypatch.setattr(driver, "_inputs_8l", lambda cfg: cfg["cases"])
    monkeypatch.setattr(
        driver.sys.modules[driver.__package__],
        "island_priority_study",
        SimpleNamespace(run=run),
        raising=False,
    )
    driver._worker(work)
    assert json.loads(capsys.readouterr().out)["complete"]
    assert invoke("status-priority")["summary"]["complete"]
    driver._save(work / "campaign.json", {**expected, "priority": False})
    with pytest.raises(ValueError, match="Changed Gadi campaign"):
        driver._worker(work)


def test_priority_preflight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject incompatible 96- and 384-direction views and parent weights before PBS."""
    _, ordered, refined, _ = _parents(tmp_path, monkeypatch)
    root = tmp_path / "separate"
    monkeypatch.setenv("PC_STATIC_PRIORITY_ROOT", str(root))
    monkeypatch.setattr(driver.subprocess, "check_output", lambda *a, **kw: "new")
    monkeypatch.setattr(driver.sys, "argv", ["driver", "submit-priority"])
    monkeypatch.setattr(
        driver, "_pbs", lambda *a, **kw: pytest.fail("Unexpected PBS call")
    )
    for item in (
        next(ordered.glob("ordered_*_96.npz")),
        next(ordered.glob("ordered_*_384.npz")),
        next(refined.glob("model_except_*.json")),
    ):
        data = item.read_bytes()
        item.write_bytes(b"")
        with pytest.raises(FileNotFoundError, match=item.name):
            driver.main()
        item.write_bytes(data)
    assert not root.exists()
