"""Ablation controls: the same targets, training cells, budgets and endpoint decisions."""
import unittest
from unittest.mock import patch

import numpy as np

from . import core_model as ablation
from . import model as ordinal


def fixture():
    random = np.random.default_rng(1821)
    size = (9, 9, 9)
    cap = 1. + random.random(size)
    src = .12 * cap * random.random(size)
    base = random.random(size) ** 14
    anchor = random.random(size) ** 8
    truth = random.random(size)
    inputs = dict(source=src, capacity=cap, native_es_xHI=random.random(size))
    return inputs, dict(xHI=base), dict(xHI=anchor, xHII=1.-anchor), truth


class CoreWeightAblation(unittest.TestCase):
    def test_same_training_cells_and_targets(self):
        inp, base, parent, truth = fixture()
        upper = np.full_like(truth, .97)
        q = ordinal._mean(base["xHI"], inp["capacity"])
        original_x, original_y, original_w = ordinal._training_rows(
            7, 6.5, inp, base, parent, truth, upper, q, 256.)
        take, y, w, core = ablation._sample(7, 6.5, inp, base, parent, truth, upper)
        x = ablation._features("full32", inp, base, parent, upper, q, 256., take)
        np.testing.assert_array_equal(x, original_x)
        np.testing.assert_array_equal(y, original_y)
        np.testing.assert_array_equal(w, original_w)
        np.testing.assert_array_equal(core, truth.ravel()[take] > .9)
        self.assertTrue(np.any((y > .9) != core))

    def test_weight_changes_only_relative_contribution(self):
        weights = np.array([.1, .4, .2, .3])
        core = np.array([False, True, False, True])
        self.assertIs(ablation._cell_weights(weights, core, 1.), weights)
        for factor in ablation.WEIGHTS:
            changed = ablation._cell_weights(weights, core, factor)
            np.testing.assert_allclose(changed.sum(), weights.sum())
            ratios = changed / weights
            self.assertAlmostEqual(ratios[0], ratios[2])
            self.assertAlmostEqual(ratios[1], ratios[3])
            self.assertAlmostEqual(ratios[1] / ratios[0], factor)

    def test_compact_direct_features_equal_full_subset(self):
        inp, base, parent, truth = fixture()
        q = ordinal._mean(base["xHI"], inp["capacity"])
        upper = np.maximum(truth, .01)
        full = ablation._features("full32", inp, base, parent, upper, q, 256.)
        compact = ablation._features("compact8", inp, base, parent, upper, q, 256.)
        np.testing.assert_array_equal(compact, full[:, ablation._COMPACT])

    def test_profile_only_is_original_anchor_rank_without_network_features(self):
        inp, base, parent, truth = fixture()
        cap = inp["capacity"]
        inp["source"] = 1.2 * cap
        mass = ordinal._mean(parent["xHI"], cap)
        emitted = np.sum(inp["source"], dtype=np.longdouble)
        used = np.sum(cap, dtype=np.longdouble) * (1 - np.longdouble(mass))
        parent["predicted_unabsorbed_photons"] = float(emitted - used)
        physics = dict(inventory={"width": 0}, profiles=[(1, .05, (ordinal._QUANTILES * 1.6).tolist())],
                       correction_weight=[(1, .05, 1.)])
        shared = dict(dimension=9, box_len=256.)
        fit = dict(schema=ablation.SCHEMA, scope="late", physics=physics, heads={}, **shared)
        original = dict(schema="late-island-rank-1", **physics, **shared)
        with patch.object(ordinal, "local_bound", return_value=np.ones_like(truth)), \
                patch.object(ablation, "_features", side_effect=AssertionError("Unused features were built")):
            control = ordinal.predict(original, inp, base, parent, 6.4, 256., variant="anchor_rank")
            out = ablation.predict(fit, inp, base, parent, 6.4, 256., variant="profile_only")
        for name in ("xHI", "xHII", "predicted_unabsorbed_photons", "predicted_absorbed_photons"):
            np.testing.assert_equal(control[name], out[name])

    def test_whole_history_conserves_parent_inventory_in_active_era(self):
        inp, base, parent, truth = fixture()
        cap = inp["capacity"]
        base["xHI"] = np.full_like(truth, .8)
        parent["xHI"] = .7 + .1 * truth
        parent["xHII"] = 1. - parent["xHI"]
        # Keep this toy photon field physical at the chosen parent H II fraction.
        inp["source"] = .3 * cap
        atoms = cap.sum(dtype=np.longdouble)
        emitted = inp["source"].sum(dtype=np.longdouble)
        actual_ion = np.sum(np.multiply(parent["xHII"], cap, dtype=np.longdouble))
        parent["predicted_unabsorbed_photons"] = float(emitted - actual_ion)
        physics = dict(inventory={}, profiles=[(1, .8, (ordinal._QUANTILES * 1.15).tolist())],
                       correction_weight=[(1, .8, 1.)])
        fit = dict(schema=ablation.SCHEMA, scope="all_epochs", heads={"compact8_w2":dict(
            network={}, feature_set="compact8")}, physics=physics, dimension=9, box_len=256.)
        with patch.object(ordinal, "local_bound", return_value=np.ones_like(truth)), \
                patch.object(ablation, "_rank", return_value=truth.ravel()), \
                patch.object(ordinal.inventory, "predict", side_effect=AssertionError("late budget used at q=.8")):
            result = ablation.predict(fit, inp, base, parent, 9., 256., variant="compact8_w2")
            self.assertFalse(np.array_equal(result["xHI"], parent["xHI"]))
            self.assertAlmostEqual(ordinal._mean(result["xHI"], cap), ordinal._mean(parent["xHI"], cap), places=13)
            self.assertEqual(result["predicted_unabsorbed_photons"], parent["predicted_unabsorbed_photons"])
            self.assertLess(abs(float(atoms * ordinal._mean(result["xHII"], cap)
                                      + result["predicted_unabsorbed_photons"] - emitted)), 1.e-10)
            for v in (0., 1.):
                endpoint = dict(parent, xHI=np.full_like(truth, v), xHII=np.full_like(truth, 1.-v))
                self.assertIs(ablation.predict(fit, inp, base, endpoint, 9., 256., variant="compact8_w2"), endpoint)


if __name__ == "__main__":
    unittest.main()
