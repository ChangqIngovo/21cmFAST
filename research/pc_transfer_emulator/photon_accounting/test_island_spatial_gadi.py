"""Check spatial fit isolation, resumability and science reports shared across methods."""

import numpy as np
import pytest

from . import island_distilled_gadi as g
from . import island_spatial_gadi as spatial


def test_stage_job_dag_and_reserved_spectral_seed(tmp_path):
    """Use new stages for six spatial cases and leave both sole calibration arms at their nominal exposure."""
    from . import island_distilled_gadi_train as st

    cfg = st.design(
        tmp_path, tmp_path / "study", tmp_path / "work", "r", tmp_path / "runtime"
    )
    cfg["spatial"] = True
    tasks = st._jobs(cfg, tmp_path)
    jobs = {n for n in tasks if n.startswith("standalone_stages_")}
    assert len(jobs) == 6
    assert not any(str(spatial.SPECTRAL_SEEDS[0]) in n for n in jobs)
    assert jobs <= set(tasks["standalone_fit"][1])
    for n in jobs:
        assert tasks[n][1] == [n.replace("_stages_", "_label_")]
    assert set(spatial.FIT_SEEDS).isdisjoint(spatial.SPECTRAL_SEEDS)
    assert (set(spatial.FIT_SEEDS) | set(spatial.SPECTRAL_SEEDS)).isdisjoint(
        x[1] for x in g.cases()
    )


def test_native_early_checkpoints_agree_with_full_teacher(tmp_path):
    """Replay only missing early stages and compare each to a genuine separate full 32-dose run."""
    s = np.zeros((3, 3, 3))
    c = np.ones_like(s)
    s[1, 0, 2] = 0.44 * c.size
    teacher = g.data.teacher
    original = tmp_path / "full"
    shortened = tmp_path / "early"
    original.mkdir()
    shortened.mkdir()
    ids = {"input": teacher._digest(s)}
    for work, stop in [(original, 32), (shortened, 16)]:
        _, diag = teacher._solve_doses(
            s,
            c,
            6.5,
            6.0,
            (8, 96, 32),
            1,
            work,
            ids,
            folded=True,
            retain_doses=(8, 16),
            stop_after=stop,
        )
        assert diag["relative_photon_residual"] < 2e-10
        assert diag["emitted_per_H"] == pytest.approx(0.44 * stop / 32)
    for d in (8, 16):
        file = f"prefix/dose{d:02d}.npz"
        with np.load(original / file) as a, np.load(shortened / file) as b:
            np.testing.assert_array_equal(a["ions"], b["ions"])
            assert str(a["state"]) == str(b["state"])


def test_spatial_science_report_keeps_baseline_methods(tmp_path, monkeypatch):
    """Report every method and the preregistered scientific gates together."""
    c = np.ones((8, 8, 8))
    s = np.zeros_like(c)
    s[:3] = 0.8

    def pred(s, c):
        return 1 - s / c, {"predicted_unabsorbed": 0, "relative_photon_residual": 0}

    cases = [("primary", 13, arm, 6.5, 8) for arm in g.data.ARMS]
    monkeypatch.setattr(g, "cases", lambda full=True: iter(cases))
    monkeypatch.setattr(spatial, "MODELS", {"new": "trial"})
    monkeypatch.setattr(spatial, "PRIMARY", "new")
    g._save(
        tmp_path / "campaign.json",
        g.data.signed({"multi_epoch": False, "spatial": True}),
    )
    (tmp_path / "scores").mkdir()
    methods = (*g.METHODS, "new")
    identity = dict.fromkeys(methods, "demo")
    for case in cases:
        x = pred(s, c)[0]
        row = g.score_case(
            case, dict.fromkeys(methods, pred), (s, c, x, x, 0.0, {}, {})
        )
        g._save(
            tmp_path / "scores" / (g.case_id(case) + ".json"),
            g.data.signed({**row, "identity": identity}),
        )
    report = g.report(tmp_path, identity, write=True)
    assert set(report["summary"]) == set(methods)
    assert report["selected"] == "new"
    assert report["all_scientific_gates_pass"]
    assert report["summary"]["new"]["all_shells_power_passed"] == 2
    assert report["summary"]["new"]["objects_passed"] == 2
    assert (
        report["slopes"][0]["models"]["new"]["volume"]["rising_minus_falling_pp"] == 0
    )
