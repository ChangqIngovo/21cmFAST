"""Check that replay fits use only the designated native training cases."""

import json

import numpy as np

from . import island_front_calibrate_pilot as replay
from .final_teacher_check import _checksum


def test_regenerate_from_training_coevals_without_signed_weights(monkeypatch, tmp_path):
    """The fit reads no validation or held-out target and returns its own local receipt."""
    root, old = tmp_path / "four", tmp_path / "two"
    allowed = (*replay.data.TRAIN, *replay.HISTORICAL_TRAINING)
    accessed = []
    c = np.ones((4, 4, 4))
    x = np.linspace(0.2, 0.99, c.size).reshape(c.shape)
    s = c * 0.8
    h = np.broadcast_to(x, (7, *c.shape))
    base = np.clip(x + 0.001 * x * (1 - x), 0, 1)
    parent = {
        "parent_schema": "island-fluence-v3",
        "model": {"shape": [16] * 3},
        "bundle_sha256": "parent-file",
        "model_sha256": "parent-coeff",
    }
    monkeypatch.setattr(replay.parent, "load_bundle", lambda *_args, **_kw: parent)
    monkeypatch.setattr(replay, "_draw", lambda _: (s, c))

    def fine(path, seed, directions, source, capacity):
        assert seed in allowed
        assert directions == 1536
        assert path == (old if seed in replay.HISTORICAL_TRAINING else root)
        accessed.append(seed)
        return x, {
            "checkpoint_sha256": str(seed),
            "source_sha256": "s",
            "capacity_sha256": "c",
        }

    monkeypatch.setattr(replay.data, "_read", fine)

    def prepare(*_args, retain_front=False, **_kw):
        assert retain_front
        return {"front_context": (h, 3, c, 64.0)}

    monkeypatch.setattr(replay.monotone, "prepare", prepare)
    monkeypatch.setattr(replay.monotone, "from_prepared", lambda _: (base, {}))
    out = tmp_path / "generated.json"
    digest = replay.calibrate(tmp_path / "parent", root, old, out)
    record = json.loads(out.read_text())
    assert digest == record.pop("sha256")
    assert digest == _checksum(record)
    assert tuple(accessed) == allowed
    assert record["model"]["training_seeds"] == sorted(allowed)
