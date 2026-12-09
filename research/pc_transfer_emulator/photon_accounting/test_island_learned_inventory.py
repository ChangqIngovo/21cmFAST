import numpy as np
import pytest

from research.pc_analytic_emulator.late_candidate import local_bound

from . import island_learned_inventory as inventory


def training_row(seed, energy, *, complete=False, redshift=6.5):
    rng = np.random.default_rng(seed)
    c = np.exp(rng.normal(0, .4, (4, 4, 4)))
    s = np.exp(rng.normal(0, 1, c.shape))
    s *= energy * c.sum() / s.sum()
    inventory_per_h = max(0., energy - 1.) + (0. if complete else min(.0003, energy))
    row = dict(seed=seed, s=s, c=c, redshift=redshift, box_len=8., periods=8,
               unabsorbed_per_H=inventory_per_h)
    if complete:
        row["xhi"] = np.zeros_like(c)
    return row


def test_native_prediction_obeys_local_and_global_inventory_and_monotonicity():
    rows = [training_row(i, e) for i in (1, 2, 3) for e in (.55, .85, 1.03)]
    model = inventory.fit(rows, training_seeds=[1, 2, 3])
    source, c = rows[0]["s"], rows[0]["c"]
    previous = previous_absorbed = 0.
    for energy in (0., .22, .78, .90, .999, 1., 1.001, 1.3, 2.5):
        s = source * (energy / .55)
        reserve = inventory.predict(model, s, c, redshift=6.5, box_len=8.)
        if energy == 0.:
            assert reserve == 0.
        max_neutral = np.average(local_bound(s, c, 6.5, 8.), weights=c)
        assert max(0., energy - 1) - 1e-14 <= reserve <= energy - 1 + max_neutral + 1e-14
        assert reserve + 2e-14 >= previous
        assert energy - reserve + 2e-14 >= previous_absorbed
        previous, previous_absorbed = reserve, energy - reserve


def test_impossible_inventory_is_refused_and_training_split_is_enforced():
    row = training_row(1, .87)
    with pytest.raises(ValueError, match="outside training_seeds"):
        inventory.fit([row], training_seeds=[2])
    with pytest.raises(ValueError, match="outside the physical"):
        inventory.fit([{**row, "unabsorbed_per_H": 2}], training_seeds=[1])


def test_local_absorption_eliminates_spurious_late_neutral_mass():
    model = inventory.fit([training_row(1, .9)], training_seeds=[1])
    c = np.ones((4, 4, 4))
    reserve = inventory.predict(model, 2 * c, c, redshift=10., box_len=8.)
    assert reserve == 1.


def test_empirical_completion_requires_repeated_seeds_and_matching_coeval():
    rows = [training_row(i, 1.2, complete=True) for i in (1, 2)]
    one = inventory.fit(rows[:1], training_seeds=[1])
    assert one["completed_energy_per_H"] == {}
    both = inventory.fit(rows, training_seeds=[1, 2])
    key = inventory._geometry_key(4, 8., 6.5, 8)
    assert set(both["completed_energy_per_H"]) == {key}
    c, s = rows[0]["c"], rows[0]["s"] * 1.1
    e = s.sum(dtype=np.longdouble) / c.sum(dtype=np.longdouble)
    assert inventory.predict(both, s, c, redshift=6.5, box_len=8.) == pytest.approx(e - 1., abs=1.e-15)
