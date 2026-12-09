"""Check reproducible train-only selection and export of a native-inference model."""

from pathlib import Path

import numpy as np
import pytest

from . import island_distilled_data as data
from . import island_distilled_emulator as emulator
from . import island_distilled_train as train


def test_fidelity_and_seed_selection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Limit pretraining fields to the spatial fit and preserve held-out seeds."""
    cube = np.ones((3, 3, 3))
    high = tmp_path / "calibration"
    low = tmp_path / "pretraining"
    for path, seed in ((high, 11), (high, 12), (low, 13)):
        data.store(
            path,
            0.5 * cube,
            cube,
            0.5 * cube,
            0.0,
            seed=seed,
            arm="dense",
            redshift=6.5,
            box_len=6.0,
            periods=8,
            directions=1536,
            doses=32,
            fidelity="native" if path == high else "angular_front",
        )
    hi, lo = data.build_manifest(high), data.build_manifest(low)
    seen = {}

    def fit_field(samples, *, training_seeds):
        seen["field"] = sorted(int(row[0]) for row in samples)
        assert sorted(training_seeds) == [11, 13]
        return {}

    def fit_budget(samples, *, training_seeds):
        seen["inventory"] = sorted(int(row["seed"]) for row in samples)
        assert sorted(training_seeds) == [11]
        return {}

    monkeypatch.setattr(train, "_fit_field", lambda name: fit_field)
    monkeypatch.setattr(train.inventory, "fit", fit_budget)
    model = train.fit_manifests([hi], field_only=[lo], exclude_seeds=[12])
    assert seen == {"field": [11, 13], "inventory": [11]}
    assert (
        model["training"]["calibration_rows"]
        == model["training"]["field_only_rows"]
        == 1
    )
    p = tmp_path / "weights.json"
    emulator.save(p, model)
    assert emulator.load(p) == model


def test_rejects_empty_calibration(tmp_path: Path) -> None:
    """Fail clearly if the requested split excludes every labelled calibration pair."""
    cube = np.ones((3, 3, 3))
    data.store(
        tmp_path,
        cube * 0.5,
        cube,
        cube * 0.5,
        0.0,
        seed=7,
        arm="dense",
        redshift=6.5,
        box_len=6.0,
        periods=8,
        directions=1536,
        doses=32,
        fidelity="native",
    )
    with pytest.raises(ValueError, match="calibration"):
        train.fit_manifests([data.build_manifest(tmp_path)], exclude_seeds=[7])


def test_refuses_manifest_replacement_between_heads(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A calibration file replaced during spatial fitting cannot be silently used by the scalar head."""
    cube = np.ones((3, 3, 3))
    data.store(
        tmp_path,
        cube / 2,
        cube,
        cube / 2,
        0.0,
        seed=5,
        arm="dense",
        redshift=6.5,
        box_len=6.0,
        periods=8,
        directions=1536,
        doses=32,
        fidelity="native",
    )
    manifest = data.build_manifest(tmp_path)

    def change_manifest(rows, **kw):
        assert len(list(rows)) == 1
        manifest.write_bytes(manifest.read_bytes() + b"\n")
        return {}

    monkeypatch.setattr(train, "_fit_field", lambda name: change_manifest)
    with pytest.raises(ValueError, match="manifest changed during fit"):
        train.fit_manifests([manifest])
