"""Check that independent physical and morphology targets are enforced together."""

import numpy as np

from . import island_v3_study as study


def test_correct_field_and_reserve_pass_and_wrong_partition_fails():
    """Global totals alone do not certify the unabsorbed photon count."""
    c = np.ones((8,) * 3)
    ref = np.full_like(c, 0.2)
    ref[1:3, 2:4, 3:5] = 0.96
    s = (1 - ref) + 0.002
    reserve = 0.002 * c.size

    def score(r):
        return study.assess(
            ref, ref, ref, s, c, 6.5, 16.0, {"predicted_unabsorbed": r}, reserve
        )

    row = score(reserve)
    assert row["scientific_pass"]
    assert row["islands"]["stable_teacher_islands_recovered"] == 1
    failure = score(0.0)
    assert failure["gates"]["power"]
    assert not failure["gates"]["reserve"]
    assert not failure["scientific_pass"]


def test_ionized_endpoint_and_unmatched_island():
    """A fully ionized teacher has no defined relative spectrum or stable islands."""
    s = c = np.ones((8,) * 3)
    ref = np.zeros_like(c)
    row = study.assess(
        ref, ref, ref, s, c, 6.5, 16.0, {"predicted_unabsorbed": 0.0}, 0.0
    )
    assert row["scientific_pass"]
    assert row["power"]["raw_max"] is None
    bad = ref.copy()
    bad[0, 0, 0] = 1
    row = study.assess(
        bad, ref, ref, s, c, 6.5, 16.0, {"predicted_unabsorbed": 1.0}, 0.0
    )
    assert not row["gates"]["objects"]
    assert not row["gates"]["endpoint"]


def test_local_reverse_is_visible_despite_correct_mean(monkeypatch):
    """Even a single increasing grid can fail the monotonicity test."""
    c = np.ones((8,) * 3)

    def predict(name, model, s, cap, **geo):
        f = 0.6 - 0.1 * s
        f[0, 0, 0] = 0.4 + 0.1 * s[0, 0, 0]
        return f, {}

    monkeypatch.setattr(study, "predict_native", predict)
    r = study.response_check("test", {}, c, c, redshift=6.5, box_len=16.0)
    assert r["contracting"]
    assert not r["pass"]
    assert r["reversing_cells"] == 1


def test_power_at_saturation_keeps_literal_bins_and_resolves_two_ulps():
    """An adjacent binary64 capacity is unresolved while a larger surviving grid is tested."""
    rng = np.random.default_rng(62319)
    c = rng.uniform(0.8, 1.2, (8, 8, 8))
    s = 1.5 * c
    x = np.zeros_like(c)
    fine = 1.0 - np.nextafter(c, 0.0) / c
    ref = float(s.sum() - np.sum((1.0 - fine) * c))
    row = study.assess(
        x, fine, x, s, c, 6.5, 16.0, {"predicted_unabsorbed": 0.5 * c.sum()}, ref
    )
    assert row["gates"]["power"]
    assert row["gates"]["endpoint"]
    assert not row["power"]["literal_pass"]
    assert not row["literal_endpoint_pass"]
    assert row["power"]["raw_max"] is None
    assert any(b["literal_signed_raw"] == -1.0 for b in row["power"]["bins"])
    c[0, 0, 0] = 1
    fine[0, 0, 0] = 1.0 - np.nextafter(np.nextafter(1.0, 0), 0)
    assert not study._power(x, fine, c, 16.0)["pass"]
    assert not study._power(fine, x, c, 16.0)["pass"]


def test_many_small_transfer_fields_do_not_outvote_a_native_failure():
    """Prefer the candidate passing both cohorts, then preserve native-field priority."""
    c = np.ones((8, 8, 8))
    x = np.ones_like(c)
    x[1:3, 3:4, 2:4] = 0.8
    good = study.assess(x, x, x, 1 - x, c, 6.5, 16.0, {"predicted_unabsorbed": 0}, 0)
    bad = {
        **good,
        "scientific_pass": False,
        "gates": {**good["gates"], "reserve": False},
    }
    native = {"a": [good, good], "b": [good, bad]}
    transfer = {"a": [good, bad] * 7, "b": [good] * 14}
    assert study.choose_validation(native, transfer) == "a"
    native["b"] = [good, good]
    assert study.choose_validation(native, transfer) == "b"
