"""Check split isolation and read-only treatment of incomplete synthetic labels."""

import json
from pathlib import Path

import numpy as np
import pytest

from . import island_generalization as study
from . import island_pilot as pilot
from .pretraining_audit import SPLITS as PRODUCTION


def test_refinement_and_split() -> None:
    """Each blind seed is new and receives the finer angular reference."""
    development = set(study.TRAIN) | set(study.VALIDATION)
    assert set(study.TRAIN).isdisjoint(study.VALIDATION)
    assert set(study.BLIND).isdisjoint(development | {pilot.BLIND})
    assert set(study.BLIND).isdisjoint(set().union(*PRODUCTION.values()))
    assert len(study.BLIND) == 3
    assert all(study.angular_pair(seed) == (96, 384) for seed in development)
    assert all(study.angular_pair(seed) == (384, 1536) for seed in study.BLIND)
    with pytest.raises(ValueError, match="outside"):
        study.angular_pair(pilot.BLIND)


def test_sample_rejects_unfinished_transport(tmp_path: Path) -> None:
    """Scoring cannot advance an unfinished teacher as a side effect."""
    seed = study.BLIND[0]
    folder = tmp_path / f"seed{seed}" / "d384"
    folder.mkdir(parents=True)
    path = folder / "checkpoint.npz"
    np.savez(path, state=json.dumps({"completed": 28}))
    original = path.read_bytes()
    with pytest.raises(ValueError, match="incomplete"):
        study.sample(tmp_path, seed)
    assert path.read_bytes() == original
    assert not (folder.parent / "d1536").exists()
