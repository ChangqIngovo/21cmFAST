import numpy as np
from research.pc_analytic_emulator.late_campaign.island_runtime import inventory


def test_held_out_smoothing_and_conservative_reserve():
    # Photon-rich dense source cells and dark cells leave a feasible neutral range.
    cap = np.ones((6, 6, 6))
    src = np.zeros_like(cap)
    src[::2] = 3.
    inputs = {"source": src, "capacity": cap, "native_es_xHI": np.full_like(cap, .08)}
    samples = []
    for seed in (101, 102, 103):
        for z, q in [(6.2, .002), (6.3, .008), (6.4, .03)]:
            field = np.where(src == 0, q * 2., 0.)
            anchor = {"xHI": field, "predicted_unabsorbed_photons": src.sum() - cap.sum() * (1 - q)}
            samples.append(inventory.sample(seed, z, inputs, {}, anchor, field * 1.15))
    weights = inventory.fit(samples)
    assert weights["width"] > 0
    target, reserve = inventory.predict(weights, inputs, {}, anchor, 6.4, 256.)
    assert q < target <= 1.15 * q
    assert abs(src.sum() - cap.sum() * (1 - target) - reserve) < 1.e-11
    anchor = {"xHI": np.zeros_like(cap), "predicted_unabsorbed_photons": src.sum() - cap.sum()}
    assert inventory.predict(weights, inputs, {}, anchor, 6., 256.) == (0., anchor["predicted_unabsorbed_photons"])


def test_single_seed_and_zero_bias_choose_original_budget():
    rows = [dict(seed=seed, z=6., q=.03, truth=.03, floor=0., features=[-3., -2., .5]) for seed in (1, 2)]
    assert inventory.fit(rows)["width"] == 0.
    assert inventory.fit(rows[:1])["width"] == 0.
