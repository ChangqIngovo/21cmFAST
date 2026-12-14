"""Exercise coeval, response and topology gates on small periodic cubes."""

import json

import numpy as np
import pytest

from . import island_cached_study as cached
from . import island_validation_score as score


def _field(truth, x=None, *, z=6.5, length=16, c=None, stopped=True, reserve=0.0):
    c = np.ones_like(truth) if c is None else c
    return score.field(
        truth if x is None else x,
        {"reserve": reserve, "onset_stopped": stopped},
        (1 - truth) * c,
        c,
        truth,
        truth,
        redshift=z,
        box_len=length,
    )


def _entry(falling, rising):
    return {
        "fields": {"falling": falling, "rising": rising},
        "response": score.pair(falling, rising),
    }


def test_cached_parity_and_geometry():
    """Retain all original 8L fields and gate results while honoring geometry."""
    rng = np.random.default_rng(9050)
    c = rng.uniform(0.2, 2.0, (8,) * 3)
    fine = rng.random(c.shape)
    source = (1 - fine) * c
    forecast = fine * 0.975
    audit = {"onset_stopped": True, "reserve": 0.0}
    expected = cached._summary(cached._assess(forecast, audit, (source, c, fine, fine)))
    legacy = _field(fine, forecast, c=c)
    assert {key: legacy[key] for key in expected} == expected
    larger = _field(fine, forecast, c=c, z=7.8, length=256)
    assert larger["redshift"] == 7.8
    assert larger["power"]["bins"][0]["k"] * 16 == legacy["power"]["bins"][0]["k"]
    assert larger["power"]["primary_applicable"]
    assert larger["all_shell_raw_max"] == pytest.approx(1 - 0.975**2)
    assert larger["all_shell_normalized_max"] < 1e-12
    assert larger["gates"]["power"]
    assert not larger["gates"]["ledger"]
    assert not _field(fine, 0.974 * fine, c=c)["gates"]["power"]
    with pytest.raises(ValueError, match="redshift"):
        score.pair(legacy, larger)
    json.dumps(larger, allow_nan=False)


def test_endpoints():
    """Keep neutral, ionized and empty reference ratios distinct from failures."""
    one = np.ones((8,) * 3)
    floor = 1 - np.nextafter(one, 0)
    ionized = _field(0 * one, floor, z=6.4)
    assert ionized["coeval_pass"]
    assert not ionized["literal_endpoint_pass"]
    assert ionized["stable_island_recall"] is None
    assert ionized["primary_raw_max"] is None
    assert not ionized["power"]["applicable"]
    bad = _field(0 * one, 2 * floor)
    assert not bad["gates"]["power"]
    assert not bad["gates"]["endpoint"]
    neutral = _field(one, z=10)
    assert neutral["coeval_pass"]
    assert neutral["relative_photon_residual"] == 0
    assert neutral["topology"]["stable_total"] == 1
    assert not neutral["power"]["applicable"]
    c = one.copy()
    c[0, 0, 0] = 1.5
    assert _field(one, c=c)["power"]["applicable"]
    report = score.aggregate([_entry(ionized, ionized), _entry(neutral, neutral)])
    assert report["power_applicable_fields"] == report["primary_applicable_fields"] == 0
    assert report["all_checks_passed"]
    assert report["stable_applicable_fields"] == 2
    assert report["all_shell_normalized_max"] is None
    json.dumps(report, allow_nan=False)


def test_empty_primary_and_false_islands():
    """Check occupied high-k shells, strict xHI cut, periodic seam and false counts."""
    tiny = np.full((2,) * 3, 0.5)
    x = tiny.copy()
    x[0, 0, 0] = 0.6
    row = _field(tiny, x)
    assert row["power"]["primary_shells"] == 0
    assert not row["power"]["primary_applicable"]
    assert not row["gates"]["power"]
    truth = np.full((8,) * 3, 0.9)
    truth[[0, -1], 0, 0] = 1
    truth[3, 4, 4] = 1
    x = truth.copy()
    x[3, 4, 4] = 0.9
    x[5, 5, 5] = 1
    row = _field(truth, x)
    assert row["grid"]["tp"] == 2
    assert row["grid_errors"] == 2
    assert row["topology"]["stable_total"] == 2
    assert row["topology"]["missed_1"] == row["topology"]["false_1"] == 1
    assert not row["gates"]["objects"]
    report = score.aggregate([_entry(row, _field(truth))])
    assert report["stable_recovered"] == 3
    assert report["stable_total"] == 4
    assert report["min_stable_island_recall"] == 0.5
    assert report["passing_fields"] == report["passing_slope_pairs"] == 1
    assert report["max_mae"] == row["mae"]
    assert not report["all_checks_passed"]


def test_exact_object_cut_and_no_stable_component():
    """One loss in 20 passes. A false island fails even without a stable target."""
    truth = np.full((8,) * 3, 0.75)
    truth[::2, ::2, 0] = 1
    truth[::2, 0, 2] = 1
    x = truth.copy()
    x[0, 0, 0] = 0.75
    row = _field(truth, x)
    assert row["stable_island_recall"] == 0.95
    assert row["gates"]["objects"]
    x[2, 0, 0] = 0.75
    row = _field(truth, x)
    assert not row["gates"]["objects"]
    assert row["topology"]["gap_95"] == 1
    empty = np.full_like(x, 0.75)
    row = _field(empty, x)
    assert row["stable_island_recall"] is None
    assert row["false_islands"] == 18
    assert not row["gates"]["objects"]


def test_reserve_and_onset():
    """Use absolute inventory and reject missing convergence despite exact xHI."""
    c = np.full((8,) * 3, 2.0)
    truth = c * 0.25
    row = score.field(
        truth,
        {"reserve": 0.125, "onset_stopped": True},
        0.625 * c,
        c,
        truth,
        truth,
        redshift=8.0,
        box_len=256,
        reference_unabsorbed=c.sum() / 8,
    )
    assert row["coeval_pass"]
    assert not row["reference_reserve_inferred"]
    assert row["reference_reserve_per_H"] == 0.125
    assert row["reference_relative_photon_residual"] == 0.0
    assert not _field(truth, stopped=False)["coeval_pass"]
    assert not _field(truth, reserve=2e-7)["gates"]["reserve"]
    with pytest.raises(TypeError, match="boolean"):
        _field(truth, stopped="False")


def test_paired_responses():
    """Report signs separately from amplitude and reject stale paired responses."""
    base = np.full((8,) * 3, 0.5)
    falling = _field(base)
    small = _field(base + 0.005, base - 0.004)
    large = _field(base + 0.1, base - 0.1)
    a, b = _entry(falling, small), _entry(falling, large)
    assert a["response"]["pair_pass"]
    assert not b["response"]["pair_pass"]
    assert a["response"]["mass_xhi"]["sign_agrees"] is None
    assert b["response"]["mean_xhi"]["sign_agrees"] is False
    report = score.aggregate(iter([a, b]))
    assert report["volume_sign_resolved_pairs"] == 1
    assert report["volume_sign_agree_pairs"] == 0
    assert report["max_abs_mass_slope_error_pp"] == pytest.approx(20)
    assert report["passing_slope_pairs"] == 1
    assert not report["all_checks_passed"]
    with pytest.raises(ValueError, match="Response"):
        score.aggregate([{**a, "response": b["response"]}])
    with pytest.raises(ValueError, match="at least one"):
        score.aggregate([])
