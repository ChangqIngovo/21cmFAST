import unittest

import numpy as np

from .threshold_scan import diagnostics, scalar_at_saturation, scan


class ThresholdScanTests(unittest.TestCase):
    @staticmethod
    def simulation(factor):
        # Analytic fixture for the scan algorithm. Only the native replay in run()
        # can establish the actual behavior of 21cmFAST.
        shape = (2, 2, 2)
        c = np.ones(shape)
        e = .5 * factor
        continuous = np.full(shape, max(0., 1.-e))
        barrier = continuous.copy()
        barrier[0, 1, 0] = 1. if factor < 1.0321 else 0.
        return dict(factor=factor, c=c, emitted_per_H=e,
                    fields={"stock_ES": barrier, "global_budget_ES": continuous, "periodic": continuous})

    def test_distinguishes_native_step_and_continuous_response(self):
        result = scan(self.simulation, depth=10)
        self.assertEqual(result["selected_cell"], [0, 1, 0])
        self.assertAlmostEqual(result["input_delta_factor_retained"], 1/1024)
        self.assertEqual(result["response"]["stock_ES"]["selected_cell_jump_fraction_retained"], 1.)
        self.assertAlmostEqual(result["response"]["global_budget_ES"]["selected_cell_jump_fraction_retained"], 1/1024)
        finest = result["steps"][-1]
        self.assertLess(finest["yield_factor_left"], 1.0321)
        self.assertGreaterEqual(finest["yield_factor_right"], 1.0321)
        self.assertAlmostEqual(finest["methods"]["periodic"]["closed_target_delta_error"], 0.)
        self.assertGreater(finest["methods"]["stock_ES"]["closed_target_delta_error"], .12)

    def test_continuous_saturation_kink(self):
        sides = scalar_at_saturation(self.simulation, 2.)
        self.assertAlmostEqual(sides["left"]["methods"]["periodic"]["delta_ions_over_delta_source"], 1.)
        self.assertAlmostEqual(sides["right"]["methods"]["periodic"]["delta_ions_over_delta_source"], 0.)

    def test_unchanged_density_and_input_resolution_required(self):
        a, b = self.simulation(.9), self.simulation(1.)
        b["c"][0, 0, 0] += .001
        with self.assertRaisesRegex(ValueError, "density"):
            diagnostics(a, b, (0, 0, 0))
        with self.assertRaisesRegex(ValueError, "resolution"):
            diagnostics(a, a, (0, 0, 0))


if __name__ == "__main__":
    unittest.main()
