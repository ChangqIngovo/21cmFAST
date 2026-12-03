"""Scientific invariants for sparse transport and training-only wavelet trust."""
import numpy as np

from research.pc_analytic_emulator.late_campaign.island_runtime import model


def test_sparse_profile_respects_weighted_mass_and_local_bounds():
    rng = np.random.default_rng(42)
    shape = (16, 16, 16)
    density = rng.lognormal(size=shape)
    upper = rng.uniform(.05, 1., size=shape)
    upper[:, 1] = 0.
    rank = rng.random(shape)
    truth = np.where(rank >= .95, upper * .75, 0.)
    target = model._mean(truth, density)
    profile = model._profile(truth, upper, density)
    reconstructed = model._transport(rank, density, upper, target, np.array(profile))
    assert abs(model._mean(reconstructed, density) - target) < 2e-15
    assert np.all((reconstructed >= 0.) & (reconstructed <= upper))
    np.testing.assert_allclose(reconstructed, truth, atol=1.e-13, rtol=1.e-13)


def test_tied_ranks_are_covariant_and_capacity_can_compress_the_profile():
    rng = np.random.default_rng(43)
    shape = (16, 16, 16)
    density = rng.lognormal(size=shape)
    upper = rng.random(size=shape)
    rank = rng.integers(0, 4, size=shape)
    profile = 10. * model._QUANTILES
    target = .9999 * model._mean(upper, density)
    field = model._transport(rank, density, upper, target, profile)
    assert np.all(field <= upper)
    assert abs(model._mean(field, density) - target) < 2e-15
    def shift(arr):
        return np.roll(arr, (7, 3), axis=(0, 1))
    shifted = model._transport(shift(rank), shift(density), shift(upper), target, profile)
    np.testing.assert_allclose(shifted, shift(field), atol=2e-14, rtol=2e-14)


def test_anchor_trust_requires_both_raw_and_normalized_power():
    rng = np.random.default_rng(45)
    truth = rng.uniform(.01, .2, (16, 16, 16))
    cap = np.ones_like(truth)
    assert not model._anchor_needs_correction(truth, truth, cap, 256.)
    # Multiplication preserves normalized shape. An additive DC change to the
    # brightness preserves raw power at every nonzero mode.
    assert model._anchor_needs_correction(truth, .98 * truth, cap, 256.)
    assert model._anchor_needs_correction(truth, truth + .01, cap, 256.)
    assert model._stage_average([(1, .01, 0.), (1, .1, 1.), (2, .1, 0.)], .1) == .5


def test_trusted_anchor_and_inherited_exact_endpoint_bypass_transport():
    cap = np.ones((8, 8, 8))
    inputs = {"capacity": cap}
    base = {"xHI": .04 * cap}
    anchor = {"xHI": .05 * cap}
    model_info = dict(schema="late-island-rank-1", dimension=8, box_len=256.,
                      correction_weight=[(101, .04, 0.)])
    assert model.predict(model_info, inputs, base, anchor, 6.5, 256.) is anchor
    anchor = {"xHI": np.zeros_like(cap)}
    model_info["correction_weight"] = [(101, .04, 1.)]
    assert model.predict(model_info, inputs, base, anchor, 6., 256.) is anchor
