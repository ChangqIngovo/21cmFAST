"""Regression tests for the independent-seed input and teacher pipeline."""

import json
from pathlib import Path

import numpy as np
import pytest

from . import island_prospective as study
from . import path_scan_report


def test_planned_case_matrix() -> None:
    """Reserve all development seeds and keep blind resolutions independent."""
    assert len(study.STUDY_CASES) == 32
    assert {item[0] for item in study.STUDY_CASES.values()}.isdisjoint(
        study.SPLITS["regression"]
    )
    for split in ("train", "validation", "blind"):
        directions = (384, 1536) if split == "blind" else (96, 384)
        for seed in study.SPLITS[split]:
            for slope in ("falling", "rising"):
                for count in directions:
                    key = study.prospective_name(seed, slope, count)
                    assert study.STUDY_CASES[key] == (seed, 6.5, slope, count)


def test_matched_teacher_and_resume(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Recalibrate the native budget before transport; reuse flat and both checkpoints."""
    seed = study.SPLITS["train"][0]
    work = tmp_path / "study-commit"
    native_runs = []
    teacher_runs = []
    c = np.ones((4,) * 3, dtype="<f8")
    runtime = {"native_extension_sha256": "test"}
    monkeypatch.setattr(study, "_runtime_identity", lambda: runtime)
    monkeypatch.setitem(study.GEOMETRY, "dimension", 4)
    monkeypatch.setitem(path_scan_report.GEOMETRY, "dimension", 4)
    monkeypatch.setattr(
        study.teacher.solver, "build_identity", lambda **_: "test-kernel"
    )

    def replay(
        seed: int,
        n: int,
        hires: int,
        box: float,
        epochs: list[float],
        folder: Path,
        *,
        astro_overrides: dict,
    ) -> None:
        native_runs.append((tuple(epochs), astro_overrides.copy()))
        folder.mkdir(exist_ok=True, parents=True)
        identity = {
            "seed": seed,
            "geometry": study.GEOMETRY,
            "native_template_sha256": study.stock.TEMPLATE_SHA,
            "native_runtime": runtime,
            "astro_overrides": astro_overrides,
        }
        parent = {"identity": identity, "initial_density_sha256": "a" * 64}
        base = json.loads(study.stock.TEMPLATE.read_text())["astro_params"]["POP2_ION"]
        bright = 0.5 + 0.5 * astro_overrides["ALPHA_ESC"]
        s = np.full(
            c.shape, bright * astro_overrides.get("POP2_ION", base) / base, dtype="<f4"
        )
        fields = {"s": s, "c": c, "x": np.full(c.shape, 0.3, dtype="<f4")}
        archive = folder / "z6.5.npz"
        np.savez(archive, **fields)
        study.teacher.write(folder / "native_run.json", parent)
        study.teacher.write(
            archive.with_suffix(".json"),
            {
                **parent,
                "z": 6.5,
                "array_sha256": study.stock.fingerprint(fields),
                "archive_sha256": study.stock.digest(archive),
            },
        )

    def load(path: Path, receipt: dict) -> dict:
        with np.load(path, allow_pickle=False) as data:
            fields = dict(data)
        assert study.stock.fingerprint(fields) == receipt["array_sha256"]
        return fields

    original = study.teacher._solve_doses

    def transport(
        source: np.ndarray,
        capacity: np.ndarray,
        z: float,
        box: float,
        settings: tuple,
        threads: int,
        folder: Path,
        identity: dict,
        *,
        folded: bool,
    ) -> tuple[np.ndarray, dict]:
        teacher_runs.append((settings, threads, folded))
        return original(
            source, capacity, z, box, settings, threads, folder, identity, folded=folded
        )

    # Keep the real projected spectra and final-dose integrity checks; decouple 21cmFAST.
    monkeypatch.setattr(study.stock, "replay", replay)
    monkeypatch.setattr(study, "_load", load)
    monkeypatch.setattr(study.teacher, "_solve_doses", transport)
    first = study.prospective_name(seed, "falling", 96)
    second = study.prospective_name(seed, "rising", 96)
    for case in (first, second, first):
        study.run_prospective(work, case, 1)
        fields, neutral = study.load_prospective(work, case)
        assert np.mean(fields["s"]) == pytest.approx(0.5)
        assert np.isfinite(neutral).all()
        assert np.min(neutral) >= 0
        assert np.max(neutral) <= 1
    assert len(native_runs) == 5
    assert sum(epochs == tuple(study.redshifts()) for epochs, _ in native_runs) == 3
    assert teacher_runs == [((8, 96, 32), 1, True)] * 2
    assert (
        study.audit_prospective_splits(work, [first, second])["supplied_sample_rows"]
        == 2
    )
    path = work / first / "checkpoint.npz"
    with np.load(path, allow_pickle=False) as data:
        ions, state = data["ions"], str(data["state"])
    ions.flat[0] = -1
    study.teacher.archive(path, ions=ions, state=state)
    with pytest.raises(ValueError, match="checkpoint"):
        study.load_prospective(work, first)
