"""Compare the optional packed label generator to the frozen stock solver."""
import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np

from research.pc_analytic import packed_reference, solver
from research.pc_matched.rt import MPC_CM


class PackedReferenceTests(unittest.TestCase):
    def test_across_opacities_and_thread_counts(self):
        rng = np.random.default_rng(431)
        capacity = rng.uniform(.25, 1.7, size=(8, 8, 8))
        source = rng.lognormal(-.75, 1.2, size=capacity.shape)
        source[::3, ::2, :] = 0.
        for opacity in (0., .5, 200.):
            settings = dict(box_len=8., redshift=0., sigma_cm2=opacity/MPC_CM,
                            nH_mean_comoving_cm3=1.)
            reference = solver.solve(source, capacity, directions=96, exposure_steps=32,
                                     boundary="source_periodic_cube", **settings)
            for threads in (1, 2):
                field, audit = packed_reference.solve(source, capacity, threads=threads, **settings)
                np.testing.assert_array_equal(field, 1.-reference["ionized"]/capacity)
                self.assertEqual(audit["sweeps"], reference["audit"]["sweeps"])
                self.assertLess(audit["relative_photon_residual"], 1e-13)
                for name in ("absorbed", "escaped_photons", "unresolved_photons"):
                    self.assertAlmostEqual(audit[name], reference["audit"][name], places=11)

    def test_cli_uses_only_native_source_and_capacity(self):
        with tempfile.TemporaryDirectory() as temp:
            root = Path(temp)
            source, capacity = np.zeros((4,)*3), np.ones((4,)*3)
            np.savez(root/"native.npz", s=source, c=capacity, t=np.zeros_like(source))
            args = ["packed_reference", str(root/"native.npz"), str(root/"pairs/paired.npz"),
                    "--box", "256", "--redshift", "6.25"]
            with patch.object(sys, "argv", args), patch("builtins.print"):
                packed_reference.main()
            with np.load(root/"pairs/paired.npz") as paired:
                np.testing.assert_array_equal(paired["t"], np.ones_like(source))
                self.assertEqual(json.loads(str(paired["audit"]))["relative_photon_residual"], 0.)

    def test_rejects_unsupported_grid(self):
        data = np.ones((6, 6, 6))
        with self.assertRaisesRegex(ValueError, "power-of-two"):
            packed_reference.solve(data, data, box_len=6., redshift=1.)
