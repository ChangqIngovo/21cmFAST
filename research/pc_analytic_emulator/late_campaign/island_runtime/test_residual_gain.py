import json

import numpy as np

from research.pc_analytic_emulator.late_campaign.island_runtime import residual_gain as gain


def _case(seed):
    rng = np.random.default_rng(seed)
    native = rng.uniform(.2, .8, (8, 8, 8))
    source = rng.uniform(0., 1., native.shape)
    atoms = rng.uniform(.7, 1.3, native.shape)
    frozen = native + rng.uniform(-.1, .1, native.shape)
    truth = frozen + 1.2 * frozen * (1. - frozen) * (frozen - native)
    return native, source, atoms, truth, frozen


def test_supervised_gain_recovers_signed_correction_on_another_field():
    model = json.loads(json.dumps(gain.fit([_case(12), _case(13)])))
    x, s, c, teacher, frozen = _case(14)
    # Keep the frozen model's budget at inference, independently of teacher.
    q = np.sum(c * frozen) / c.sum()
    pred = gain.predict(model, x, s, c, frozen, q)
    assert np.any((pred - frozen) > 0.) and np.any((pred - frozen) < 0.)
    assert np.abs(pred - teacher).mean() < .2 * np.abs(frozen - teacher).mean()
    np.testing.assert_allclose(np.sum(c * pred) / c.sum(), q, rtol=0, atol=1.e-14)


def test_perfect_anchor_and_endpoints():
    x, s, c, _, frozen = _case(25)
    model = gain.fit([(x, s, c, frozen, frozen)])
    q = np.sum(c * frozen) / c.sum()
    np.testing.assert_allclose(gain.predict(model, x, s, c, frozen, q), frozen, atol=1e-14)
    np.testing.assert_array_equal(gain.predict(model, x, s, c, frozen, 0.), np.zeros_like(x))
    upper = np.full_like(x, .3)
    out = gain.predict(model, x, s, c, frozen, .2, upper=upper)
    assert out.max() <= .3
    np.testing.assert_allclose(np.sum(out * c) / c.sum(), .2, rtol=0, atol=1.e-14)


def test_rejects_mismatched_geometry():
    x, s, c, teacher, frozen = _case(15)
    model = gain.fit([(x, s, c, teacher, frozen)])
    with np.testing.assert_raises_regex(ValueError, "geometry"):
        gain.predict(model, x[:2], s[:2], c[:2], frozen[:2], .5)
