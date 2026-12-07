import unittest

import numpy as np
from scipy.optimize import linprog

from .continuous_history_bounds import feasible_interval


class ClosedAllocationBounds(unittest.TestCase):
    def test_uniform_density_and_exact_saturation(self):
        inventory = np.arange(1, 17, dtype=float)
        np.testing.assert_allclose(
            feasible_interval(inventory, inventory, 0.3), [0.7, 0.7]
        )
        self.assertEqual(feasible_interval(inventory, inventory, 1.01), (0.0, 0.0))

    def test_zero_capacity_cells_have_free_neutral_fraction(self):
        capacities = np.array([0.0, 0.0, 1.0, 2.0])
        arrays = np.cumsum(capacities), np.cumsum(capacities[::-1])
        self.assertEqual(feasible_interval(*arrays, 1.0), (0.0, 0.5))
        self.assertEqual(feasible_interval(*arrays, 0.0), (0.5, 1.0))
        np.testing.assert_allclose(feasible_interval(*arrays, 2.0 / 3), [0.125, 0.75])

    def test_matches_linear_program_with_partial_and_tied_cells(self):
        capacities = np.array([0.5, 0.75, 0.75, 1.0, 2.25])
        n = len(capacities)
        for supply in (0.0, 0.13, 0.25, 1.0 / 3.0, 0.95, 1.0, 1.3):
            mass = max(0.0, 1.0 - supply) * sum(capacities)
            lo, hi = feasible_interval(
                np.cumsum(capacities), np.cumsum(capacities[::-1]), supply
            )
            bounds = dict(A_eq=capacities[None], b_eq=[mass], bounds=(0.0, 1.0))
            objective = np.full(n, 1.0 / n)
            low = linprog(objective, **bounds)
            high = linprog(-objective, **bounds)
            self.assertTrue(low.success and high.success)
            np.testing.assert_allclose([lo, hi], [low.fun, -high.fun], atol=1e-12)
