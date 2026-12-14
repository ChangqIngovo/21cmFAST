"""Test the physical step and fixed-neutral-fraction diagnostics."""

from collections import defaultdict

import pytest

from . import island_validation_history as history


def _diagnostics(x, y, *, omit=None, zero=False):
    planned = {}
    data = {}
    for i, (pred, ref) in enumerate(zip(x, y, strict=True)):
        z = 10 - i
        planned[str(i)] = [1, z]
        if i == omit:
            continue
        data[z] = history.snapshot(
            {
                "mean_xhi": pred,
                "reference_xhi": ref,
                "mass_xhi": ref,
                "reference_mass_xhi": ref,
                "power": {
                    "bins": [
                        {
                            "k": 0.1,
                            "modes": 6,
                            "primary": True,
                            "prediction_power": 2 * z,
                            "reference_power": 0 if zero else z,
                        }
                    ]
                },
            }
        )
    tables = defaultdict(list)
    history.write(
        lambda name, row: tables[name].append(row),
        planned,
        {(1, "falling", "demo"): data},
    )
    return tables


def _target(rows, weight="volume"):
    return next(r for r in rows if r["target_xhi"] == 0.5 and r["weighting"] == weight)


def test_independent_crossings():
    """Interpolate each shell independently, before forming the power ratio."""
    rows = _diagnostics([0.9, 0.5, 0.1], [0.9, 0.7, 0.3])
    trend = rows["history"][0]
    assert trend["adjacent_steps"] == 2
    assert trend["max_abs_step_error_xhi"] == pytest.approx(0.2)
    assert trend["worst_z_start"] == 10
    crossing = _target(rows["crossings"])
    assert crossing["prediction_status"] == "exact"
    assert crossing["reference_status"] == "interpolated"
    assert crossing["prediction_z"] == 9
    assert crossing["reference_z"] == 8.5
    assert crossing["delta_z"] == 0.5
    assert crossing["primary_raw_max"] == pytest.approx(18 / 8.5 - 1)
    assert _target(rows["matched_power"])["signed_raw"] == pytest.approx(18 / 8.5 - 1)
    assert _target(rows["matched_power"], "mass")["signed_raw"] == 1
    assert _target(rows["crossings"], "mass")["delta_z"] == 0


def test_reversals_and_gaps():
    """Do not bridge missing epochs or silently choose one of several roots."""
    trend = [0.9, 0.4, 0.6, 0.1]
    ref = [0.9, 0.7, 0.4, 0.1]
    rows = _diagnostics(trend, ref)
    assert rows["history"][0]["prediction_reversals"] == 1
    assert rows["history"][0]["reference_reversals"] == 0
    assert _target(rows["crossings"])["prediction_status"] == "ambiguous"
    assert _target(rows["crossings"])["power_status"] == "unavailable"
    gapped = _diagnostics(trend, ref, omit=1)
    assert gapped["history"][0]["adjacent_steps"] == 1
    assert not gapped["history"][0]["complete"]
    assert _target(gapped["crossings"])["prediction_status"] == "incomplete"
    assert not gapped["matched_power"]
    for x, status in (
        ([0.5, 0.5], "ambiguous"),
        ([0.1, 0.3], "unbracketed"),
        ([0.1, 0.8], "reversed"),
    ):
        crossing = _target(_diagnostics(x, x)["crossings"])
        assert crossing["reference_status"] == status
        assert crossing["delta_z"] is None
    empty = _diagnostics([0.8, 0.2], [0.8, 0.2], zero=True)
    assert _target(empty["matched_power"])["signed_raw"] is None
    assert _target(empty["crossings"])["power_status"] == "undefined_shells"
