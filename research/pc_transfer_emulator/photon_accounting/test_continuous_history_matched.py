import unittest

import numpy as np

from .continuous_history import interpolate_power
from .continuous_history_matched import bracket


class EqualFractionSpectra(unittest.TestCase):
    def test_unique_and_ambiguous_crossings(self):
        history = {9.0: 0.9, 8.0: 0.5, 7.0: 0.1}
        self.assertEqual(bracket(history, 0.5), (8.0, 8.0, 0.0))
        np.testing.assert_allclose(bracket(history, 0.7), (9.0, 8.0, 0.5))
        for target, extra in ((1.0, {}), (0.5, {6.0: 0.5}), (0.3, {6.0: 0.6})):
            with self.assertRaisesRegex(ValueError, "one crossing"):
                bracket(history | extra, target)

    def test_target_normalization_survives_saturated_endpoint(self):
        v = interpolate_power([4, 8], [0, 0], 0.25, 0.5, 0.0)
        np.testing.assert_allclose(v["raw"], [3, 6])
        self.assertEqual(v["mean_B_at_target"], 0.375)
        self.assertIsNone(v["normalized"])
        np.testing.assert_allclose(v["target_normalized"], np.array([3, 6]) / 0.375**2)

    def test_normalization_order_changes_the_observable(self):
        v = interpolate_power([4], [1], 0.5, 2.0, 1.0)
        np.testing.assert_allclose(v["normalized"], [1.0])
        np.testing.assert_allclose(v["target_normalized"], [2.5 / 2.25])
