"""Test sealed IC groups, multi-objective selection and paired uncertainty."""

from copy import deepcopy

import numpy as np
import pytest

from . import island_competition_pilot as pilot
from . import island_distilled_score as score


def test_transfer_and_spectrum_are_fresh():
    """Keep every evaluation IC outside the extra training and development groups."""
    training = set(pilot._training((*pilot.FRONT, *pilot.EXPANDED)))
    dev = {case[0] for p in pilot.DEV for case in score._cases(p).values()}
    used = training | dev
    assert training.isdisjoint(dev)
    for p, count, seeds in zip(pilot.BLIND, (42, 12), (22, 6), strict=True):
        cases = score._cases(p)
        new = {r[0] for r in cases.values()}
        assert len(cases) == count
        assert len(new) == seeds
        assert used.isdisjoint(new)
        used |= new
        for name, case in cases.items():
            if case[1] == "dense":
                other = cases[name.replace("_dense_", "_diffuse_")]
                a, c = score._native(case)
                b, d = score._native(other)
                np.testing.assert_array_equal(c, d)
                assert not np.array_equal(a, b)
                assert a.sum() == pytest.approx(b.sum(), rel=1e-13)


def test_screen_disallows_morphology_or_spectral_losses():
    """Require frontier gains on the same controls, with no model picked on the blind data."""
    baseline = {
        "mean_MAE": 0.01,
        "monotone_and_continuous": 6,
        "fields": 6,
        "max_relative_ledger": 1e-13,
        "mask": {"fp": 3, "fn": 4},
        "islands": {"stable_teacher_islands_recovered": 5, "false_islands": 1},
        "primary_passed": 4,
        "all_shells_measurable_passed": 3,
        "placement_passed": 2,
        "joint": 2,
        "passed": {"grid": 4, "objects": 5, "reserve": 4},
        "mean_abs_mass_error": 0.001,
    }
    trial = deepcopy(baseline)
    trial["mean_MAE"] = 0.009
    assert pilot._guard(trial, baseline)
    for key in (
        "primary_passed",
        "all_shells_measurable_passed",
        "placement_passed",
        "joint",
    ):
        worse = deepcopy(trial)
        worse[key] -= 1
        assert not pilot._guard(worse, baseline)
    for key, item, change in (
        ("passed", "reserve", -1),
        ("mask", "fp", 1),
        ("mask", "fn", 1),
        ("islands", "false_islands", 1),
    ):
        worse = deepcopy(trial)
        worse[key][item] += change
        assert not pilot._guard(worse, baseline)
    assert not pilot._guard(baseline, baseline)


def test_paired_ics():
    """Keep ICs intact even when the two arms have different errors."""
    results = {}
    for p in pilot.BLIND:
        for name, m in (("response", 0.02), ("trial", 0.01)):
            results[name, p] = {
                "fields": {
                    key: {
                        "mae": m,
                        "scientific_pass": True,
                        "response": {"pass": True},
                        "power": {
                            "reference_within_one_ulp_of_ionized": False,
                            "primary_pass": True,
                        },
                    }
                    for key in score._cases(p)
                }
            }
    paired = pilot._paired(results, "trial")
    assert paired["initial_conditions"] == 28
    assert paired["lower_mae_ics"] == 28
    assert paired["relative_mae_reduction_95"] == pytest.approx([0.5, 0.5])
    assert paired["joint_pass_fraction_change_95"] == [0.0, 0.0]
