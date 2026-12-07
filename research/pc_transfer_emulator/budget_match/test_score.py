import unittest

import numpy as np

from research.pc_transfer_emulator.budget_match.score import compare


class InventoryTests(unittest.TestCase):
    def test_zero_budget(self):
        shape = (8, 8, 8)
        result = compare({"x": np.ones(shape), "s": np.zeros(shape), "c": np.ones(shape)}, 7., 1)
        self.assertIsNone(result["es_ionized_atoms_over_emitted"])
        self.assertIsNone(result["pc_absorbed_over_emitted"])
        self.assertEqual(result["field_MAE"], 0.)
        self.assertEqual(result["pc_relative_ledger"], 0.)

    def test_excess_es_ions_and_inhomogeneous_capacity(self):
        shape = (8, 8, 8)
        c = np.ones(shape)
        x = np.ones(shape, dtype="<f4")
        c[:4], x[:4] = 3., 0.
        fields = {"x": x, "s": np.full(shape, .5, dtype="<f4"), "c": c}
        result = compare(fields, 7., 1)
        self.assertEqual(result["es_xHI_mass"], .25)
        self.assertEqual(result["es_xHI_volume"], .5)
        self.assertEqual(result["es_inferred_ionized_atoms"], 768.)
        self.assertEqual(result["es_ionized_atoms_over_emitted"], 3.)
        accounted = sum(result[k] for k in ("pc_absorbed_photons", "pc_escaped_photons", "pc_unresolved_photons"))
        self.assertAlmostEqual(accounted, result["total_source_photons"])
        self.assertAlmostEqual(1.-result["pc_xHI_mass"], result["pc_absorbed_photons"]/result["total_capacity"])
        self.assertGreater(result["field_MAE"], 0.)


if __name__ == "__main__":
    unittest.main()
