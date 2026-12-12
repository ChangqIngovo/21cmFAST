"""Verify the native inventory calibration, physical bounds and endpoint ledger."""

import numpy as np
import pytest

from research.pc_analytic_emulator.late_candidate import local_bound

from . import island_distilled_emulator as emulator
from . import island_learned_inventory as inventory


def training_row(
    seed: int, energy: float, *, complete: bool = False, redshift: float = 6.5
) -> dict:
    """Create an independent coeval with an optional complete-ionization label."""
    rng = np.random.default_rng(seed)
    c = np.exp(rng.normal(0, 0.4, (4, 4, 4)))
    s = np.exp(rng.normal(0, 1, c.shape))
    s *= energy * c.sum() / s.sum()
    inventory_per_h = max(0.0, energy - 1.0) + (
        0.0 if complete else min(0.0003, energy)
    )
    row = {
        "seed": seed,
        "s": s,
        "c": c,
        "redshift": redshift,
        "box_len": 8.0,
        "periods": 8,
        "unabsorbed_per_H": inventory_per_h,
    }
    if complete:
        row["xhi"] = np.zeros_like(c)
    return row


def test_native_prediction_obeys_local_and_global_inventory_and_monotonicity():
    """Keep both absorbed and reserved counts nondecreasing with fluence."""
    rows = [training_row(i, e) for i in (1, 2, 3) for e in (0.55, 0.85, 1.03)]
    model = inventory.fit(rows, training_seeds=[1, 2, 3])
    source, c = rows[0]["s"], rows[0]["c"]
    previous = previous_absorbed = 0.0
    for energy in (0.0, 0.22, 0.78, 0.90, 0.999, 1.0, 1.001, 1.3, 2.5):
        s = source * (energy / 0.55)
        mass, reserve = inventory.predict_mass(model, s, c, redshift=6.5, box_len=8.0)
        assert reserve == inventory.predict(model, s, c, redshift=6.5, box_len=8.0)
        if energy == 0.0:
            assert reserve == 0.0
        max_neutral = np.average(local_bound(s, c, 6.5, 8.0), weights=c)
        assert 0.0 <= mass <= max_neutral + 1e-14
        assert mass == pytest.approx(1 - energy + reserve, rel=0, abs=1e-14)
        assert (
            max(0.0, energy - 1) - 1e-14 <= reserve <= energy - 1 + max_neutral + 1e-14
        )
        assert reserve + 2e-14 >= previous
        assert energy - reserve + 2e-14 >= previous_absorbed
        previous, previous_absorbed = reserve, energy - reserve


def test_impossible_inventory_is_refused_and_training_split_is_enforced():
    """Reject disallowed seeds and physically impossible training targets."""
    row = training_row(1, 0.87)
    with pytest.raises(ValueError, match="outside training_seeds"):
        inventory.fit([row], training_seeds=[2])
    with pytest.raises(ValueError, match="outside the physical"):
        inventory.fit([{**row, "unabsorbed_per_H": 2}], training_seeds=[1])


def test_local_absorption_eliminates_spurious_late_neutral_mass():
    """Require exact completion when local absorption ionizes every grid cell."""
    model = inventory.fit([training_row(1, 0.9)], training_seeds=[1])
    c = np.ones((4, 4, 4))
    reserve = inventory.predict(model, 2 * c, c, redshift=10.0, box_len=8.0)
    assert reserve == 1.0


def test_empirical_completion_requires_repeated_seeds_and_matching_coeval():
    """Transfer a complete endpoint only when independent seeds agree."""
    rows = [training_row(i, 1.2, complete=True) for i in (1, 2)]
    one = inventory.fit(rows[:1], training_seeds=[1])
    assert one["completed_energy_per_H"] == {}
    both = inventory.fit(rows, training_seeds=[1, 2])
    key = inventory._geometry_key(4, 8.0, 6.5, 8)
    assert set(both["completed_energy_per_H"]) == {key}
    c, s = rows[0]["c"], rows[0]["s"] * 1.1
    e = s.sum(dtype=np.longdouble) / c.sum(dtype=np.longdouble)
    assert inventory.predict(both, s, c, redshift=6.5, box_len=8.0) == pytest.approx(
        e - 1.0, abs=1.0e-15
    )


def test_complete_endpoint_is_exact_in_packaged_emulator() -> None:
    """Preserve a measured zero field through cancellation at E/H = 78/75."""
    rows = [training_row(i, 1.03, complete=True) for i in (1, 2)]
    model = inventory.fit(rows, training_seeds=[1, 2])
    c = np.ones((4, 4, 4))
    c.flat[0] = 12.0
    s = c.copy()
    s.flat[1] += 3.0
    # The old float(78/75) - 1 rounded above the physical floor 3/75.
    assert inventory.predict_mass(model, s, c, redshift=6.5, box_len=8.0) == (
        0.0,
        3 / 75,
    )
    field, audit = emulator.predict(
        emulator.package_model({}, model), s, c, redshift=6.5, box_len=8.0
    )
    np.testing.assert_array_equal(field, np.zeros_like(c))
    assert audit["predicted_unabsorbed"] == 3.0


def test_one_resolved_cell_blocks_completion_transfer() -> None:
    """Keep a label above the native one-ion limit out of the completion set."""
    rows = [training_row(i, 1.03, complete=True) for i in (1, 2)]
    for row in rows:
        c = row["c"]
        row["xhi"] = 1.0 - np.nextafter(c, 0.0) / c
    assert inventory.fit(rows, training_seeds=[1, 2])["completed_energy_per_H"]
    field = rows[1]["xhi"]
    field.flat[0] = np.nextafter(field.flat[0], 1.0)
    assert inventory.fit(rows, training_seeds=[1, 2])["completed_energy_per_H"] == {}


def test_partial_endpoint_survives_above_unit_emission() -> None:
    """Retain a predicted resolved tail below a measured completion threshold."""
    rows = [training_row(i, 1.03, complete=True) for i in (1, 2)]
    model = inventory.fit(rows, training_seeds=[1, 2])
    row = training_row(4, 1.005)
    mass, reserve = inventory.predict_mass(
        model, row["s"], row["c"], redshift=6.5, box_len=8.0
    )
    assert mass > 0
    assert mass == pytest.approx(reserve - 0.005, rel=0, abs=1e-14)


def test_sparse_completion_uses_native_label_convention() -> None:
    """Compare rounded ion counts after converting sparse remaining-H labels."""
    row = training_row(1, 1.03, complete=True)
    c = np.full_like(row["c"], 1.5)
    remaining = c - np.nextafter(c, 0.0)
    row.update(c=c, xhi=remaining / c, fidelity="sparse_finite_pulse")
    assert inventory._complete_label(row)
    row["xhi"].flat[0] *= 2
    assert not inventory._complete_label(row)


@pytest.mark.parametrize(("photons", "atoms"), [(120, 65), (190, 73), (575, 65)])
def test_interpolated_and_extrapolated_saturation(photons: int, atoms: int) -> None:
    """Separate fully absorbed plateaus from resolved tails at identical fluence."""
    c = np.ones((4, 4, 4))
    c.flat[0] += atoms - c.size
    s = np.zeros_like(c)
    s.flat[0] = photons
    floor = (photons - atoms) / atoms
    for training_energy in (0.98, 0.55):
        rows = [training_row(i, training_energy) for i in (1, 2)]
        model = inventory.fit(rows, training_seeds=[1, 2])
        assert model["completed_energy_per_H"] == {}
        mass, reserve = inventory.predict_mass(model, s, c, redshift=3.0, box_len=8.0)
        if training_energy == 0.98:
            assert (mass, reserve) == (0.0, floor)
        else:
            assert mass > 0.0
            assert reserve > floor
            assert mass == pytest.approx(reserve - floor, rel=0, abs=1e-15)


def test_completion_requires_independent_anchors_above_all_active_cases():
    """An isolated early completion cannot veto or establish a later boundary."""
    rows = [(1, 1.02, True), (2, 1.025, False), (3, 1.04, True)]
    assert inventory._completion_limits({"epoch": rows}) == {}
    rows.append((4, np.nextafter(1.025, np.inf), True))
    assert inventory._completion_limits({"epoch": rows}) == {}
    rows.append((5, 1.045, True))
    assert inventory._completion_limits({"epoch": rows}) == {"epoch": 1.045}
