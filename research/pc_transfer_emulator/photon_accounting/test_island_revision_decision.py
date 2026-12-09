"""Keep selection and promotion separate when a model trades recall for purity."""

from .island_revision_decision import CANDIDATES, choose, compare


def _row(found=4, false=1, error=0.05):
    return {
        "stable_total": 6,
        "stable_recovered": found,
        "false_islands": false,
        "max_raw_power_error": error,
        "max_normalized_power_error": error,
        "mae": 0.02,
        "precision": 0.95,
        "recall": 0.95,
        "valid_budget": True,
    }


def test_requires_both_reference_models_and_defined_power():
    """A trade between recovery and spurious objects cannot qualify."""
    controls = {"frozen": _row(4, 5), "old": _row(3, 1)}
    for row in (_row(3, 0), _row(5, 2), _row(5, 1, None)):
        assert not compare({**controls, "new": row}, "new", "old")["promotion_passed"]
    assert compare({**controls, "new": _row(5, 1)}, "new", "old")["promotion_passed"]


def test_selects_only_revisions_and_prioritizes_stable_island_recovery():
    """Strong grid or power scores cannot compensate for lost stable objects."""
    metrics = {
        "frozen": _row(4, 5),
        "old": _row(3, 1),
        CANDIDATES[0]: _row(4, 1, 0.06),
        CANDIDATES[1]: _row(2, 0),
        CANDIDATES[2]: _row(4, 3),
    }
    assert choose(metrics, "old") == CANDIDATES[0]
