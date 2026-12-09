"""Verify the sealed front study's native-only, matched and archived-focus score modes."""

import numpy as np
import pytest

from . import island_front_compare as compare
from . import island_front_residual as front


def test_check_unlabelled_trajectory_without_fabricating_an_accuracy_score(
    monkeypatch, tmp_path
):
    """An unscheduled target produces a paired native comparison with explicit missing truth."""
    c = np.ones((8, 8, 8))
    s = 0.2 * c
    monkeypatch.setattr(
        compare.gadi, "inputs", lambda *_: ({"s": s, "c": c}, "native-id", "ic-id")
    )
    monkeypatch.setattr(
        compare.gadi,
        "reference",
        lambda *_: pytest.fail("Unexpected reference transport read"),
    )
    result = compare._gadi_case(
        tmp_path, tmp_path, compare.gadi.HISTORY_SEEDS[0], "rising", 12.0
    )
    assert result[2:5] == (None, None, None)

    def predict(source, capacity):
        return 1 - source / capacity, {
            "predicted_unabsorbed": 0.0,
            "relative_photon_residual": 0.0,
        }

    rows = compare._compare(
        {"c2": predict, "front": predict},
        s,
        c,
        None,
        None,
        None,
        {},
        {},
        2,
        0,
        16.0,
        12.0,
    )
    assert rows["front_vs_parent_mae"] == 0
    assert rows["front_to_incumbent_wall"] is None
    assert rows["methods"]["front"]["scientific_pass"] is None
    assert rows["reference_available"] is False
    assert rows["methods"]["front"]["response"]["pass"]


def test_periodic_focus_covers_all_archived_voxels():
    """The original island and shell retain their native face coordinates."""
    c = np.arange(64.0).reshape(4, 4, 4)
    pos = {"island": [[0, 3, 2]], "shell": [[3, 3, 2], [1, 3, 2]]}
    region = compare._focus(pos, {"d1536": c, "front": c + 1})
    assert region["island"]["cells"][0] == {
        "ijk": [0, 3, 2],
        "d1536": 14.0,
        "front": 15.0,
    }
    assert region["shell"]["mae_vs_1536"]["front"] == 1.0


def test_spatial_calibration_provenance_and_endpoint_gate():
    """The learned finite-dose correction is inactive in already bounded cells."""
    c = np.ones((4, 4, 4))
    u = c.copy()
    x = np.linspace(0, 1, c.size).reshape(c.shape)
    h = np.broadcast_to(x, (9, *c.shape)).copy()
    f = np.clip(x + 0.001 * x * (1 - x), 0, 1)
    entry = (123, h, 4, u, c, x, f, 64.0)
    coeff = front.fit([entry], training_seeds=[123])
    corr = front.correction(coeff, h, 4, u, c)
    assert corr.min() >= -0.025
    assert corr.max() <= 0.025
    assert corr[0, 0, 0] == 0
    assert corr[-1, -1, -1] == 0
    assert corr[corr.shape[0] // 2].mean() > 0
    with pytest.raises(ValueError, match="Unregistered"):
        front.fit([entry], training_seeds=[111])
