"""Preflight, dispatch and idempotence for the cached topology study."""

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from . import island_static_gadi as driver
from .test_island_static_gadi import _fixture, _ordered_cache

REFINED = "69ada707bdcb13a74716fd0e0b5f91f73b6854b5"


def _parents(root: Path, monkeypatch: pytest.MonkeyPatch) -> tuple:
    base = _fixture(root, long_path=True)
    plan = driver._design(base, "new", long_path=True)
    monkeypatch.setenv("PC_STATIC_RUNS", str(root))
    monkeypatch.setenv("PC_ANGULAR_ROOT", str(root))
    monkeypatch.setenv("PC_STATIC_PROJECT", "demo77")
    for var in (
        "ORDERED_ROOT",
        "ORDERED_CACHE",
        "REFINE_ROOT",
        "REFINE_CACHE",
        "TOPOLOGY_ROOT",
    ):
        monkeypatch.delenv(f"PC_STATIC_{var}", raising=False)
    ordered = _ordered_cache(
        root / "pc_static_ordered_L256_8L_v1" / driver.COMPLETED_ORDERED_COMMIT, plan
    )
    refined = root / "pc_static_refine_L256_8L_v1" / REFINED
    refined.mkdir(parents=True)
    driver._save(
        refined / "campaign.json",
        {**plan, "ordered_cache": str(ordered), "commit": REFINED},
    )
    folds = {}
    for case in plan["cases"]:
        seed, arm = case["seed"], case["arm"]
        (ordered / f"ordered_{seed}_{arm}_96.npz").write_bytes(b"placeholder")
        (refined / f"model_except_{seed}.json").write_text("{}")
        fold = folds.setdefault(str(seed), {"boundary38": {"fields": {}}})
        fold["boundary38"]["fields"][arm] = {"mae": 0.0}
    driver._save(
        refined / "summary.json",
        {
            "schema": "ordered-refinement-v1",
            "cache": str(ordered),
            "cache_schema": "ordered-8L-readouts-v1",
            "encoder": "ordered-prefix-extended-v2",
            "complete": True,
            "periods": 8,
            "redshift": 6.5,
            "encoder_directions": 384,
            "reference_directions": 384,
            "teacher_doses": 32,
            "min_fraction": 0.2,
            "folds": folds,
        },
    )
    return plan, ordered, refined, root / "pc_static_topology_L256_8L_v1/new"


def test_topology_dispatch(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture
) -> None:
    """Pin both parents and run the topology worker once in the requested allocation."""
    plan, ordered, refined, work = _parents(tmp_path, monkeypatch)
    script = Path(__file__).with_name("run_static_gadi.sh").read_text()
    assert "-topology" in script
    assert "#PBS -m n" in script
    monkeypatch.setattr(
        driver.subprocess,
        "check_output",
        lambda args, **kw: script if args[1] == "show" else "new",
    )

    def invoke(action: str) -> dict:
        monkeypatch.setattr(driver.sys, "argv", ["driver", f"{action}-topology"])
        driver.main()
        return json.loads(capsys.readouterr().out)

    assert invoke("status") == {"directory": str(work)}
    expected = {**plan, "ordered_cache": str(ordered), "refine_cache": str(refined)}
    assert invoke("plan") == expected
    assert not work.exists()
    custom = tmp_path / "alternate" / REFINED
    custom.parent.mkdir()
    refined.rename(custom)
    monkeypatch.setenv("PC_STATIC_REFINE_ROOT", str(custom.parent))
    expected["refine_cache"] = str(custom)
    assert invoke("plan") == expected
    monkeypatch.delenv("PC_STATIC_REFINE_ROOT")
    monkeypatch.setenv("PC_STATIC_REFINE_CACHE", str(custom))
    jobs = []

    def submit(args: list, **kwargs: object) -> SimpleNamespace:
        assert args[:3] == ["qsub", "-m", "n"]
        assert "walltime=02:00:00" in args
        assert kwargs["input"] == script
        assert not any("depend" in arg for arg in args)
        jobs.append(args)
        return SimpleNamespace(returncode=0, stdout="12345.gadi-pbs")

    monkeypatch.setattr(driver, "_pbs", submit)
    monkeypatch.setattr(driver, "current_job", lambda job: job["job_id"])
    assert invoke("submit")["directory"] == str(work)
    monkeypatch.delenv("PC_STATIC_REFINE_CACHE")
    assert invoke("plan") == expected
    invoke("submit")
    assert len(jobs) == 1
    monkeypatch.setenv("PBS_JOBID", "test")
    monkeypatch.setenv("PBS_NCPUS", "32")
    monkeypatch.setattr(driver, "_inputs_8l", lambda cfg: cfg["cases"])

    def run(
        output: Path, cases: list, *, cache: Path, refined: Path, threads: int
    ) -> None:
        assert output == work
        assert cases == plan["cases"]
        assert threads == 32
        assert cache == ordered
        assert refined == custom
        driver._save(output / "summary.json", {"complete": True})

    monkeypatch.setattr(
        driver.sys.modules[driver.__package__],
        "island_topology_study",
        SimpleNamespace(run=run),
        raising=False,
    )
    driver._worker(work)
    assert json.loads(capsys.readouterr().out)["complete"]
    assert invoke("status")["summary"]["complete"]
    next(ordered.glob("ordered_*_96.npz")).write_bytes(b"")
    with pytest.raises(FileNotFoundError, match=r"96\.npz"):
        driver._worker(work)


def test_topology_preflight(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject missing inputs and incompatible parents before creating a work directory."""
    plan, ordered, refined, work = _parents(tmp_path, monkeypatch)
    bound = driver._refine_plan(plan, tmp_path, work)
    with pytest.raises(ValueError, match="separate"):
        driver._topology_cache(bound, refined, refined / "bad")
    for file, errors in (
        ("campaign.json", [{"commit": "other"}, {"scan": "wrong"}]),
        (
            "summary.json",
            [{"complete": False}, {"cache": "other"}, {"schema": "bad"}, {"folds": {}}],
        ),
    ):
        path = refined / file
        value = json.loads(path.read_text())
        for error in errors:
            driver._save(path, {**value, **error})
            with pytest.raises(ValueError, match="refin"):
                driver._topology_cache(bound, refined, work)
        driver._save(path, value)
    for item in (
        next(refined.glob("model_except_*.json")),
        next(ordered.glob("ordered_*_96.npz")),
    ):
        data = item.read_bytes()
        item.write_bytes(b"")
        with pytest.raises(FileNotFoundError, match=item.name):
            driver._topology_cache(bound, refined, work)
        item.write_bytes(data)
    assert not work.exists()
