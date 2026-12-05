import unittest

import numpy as np

from research.pc_analytic import packed_reference, sparse_reference


class SparseReferenceTests(unittest.TestCase):
    def test_sparse_and_nonlocal_finite_fields(self):
        rng = np.random.default_rng(321)
        capacity = rng.uniform(.5, 1.5, size=(16,)*3)
        source = .035*capacity
        source[4, 9, 12] = 13.
        source[10, 10, 10] = 6.
        for z in (0., 6.5, 14.):
            settings = dict(box_len=32., redshift=z)
            sparse, audit = sparse_reference.solve(source, capacity, **settings)
            reference, original = packed_reference.solve(source, capacity, **settings)
            np.testing.assert_allclose(sparse, reference, rtol=0., atol=1.e-12)
            self.assertLess(audit['relative_photon_residual'], 2.e-12)
            self.assertEqual(audit['sweeps'], original['sweeps'])
        self.assertLess(audit['explicit_hosts_initial'], 4)

    def test_empty_emission(self):
        c = np.ones((8,)*3)
        field, audit = sparse_reference.solve(np.zeros_like(c), c, box_len=16., redshift=14.)
        np.testing.assert_array_equal(field, c)
        self.assertEqual(audit['relative_photon_residual'], 0.)

    def test_invalid_grid(self):
        cells = np.ones((6,)*3)
        with self.assertRaisesRegex(ValueError, 'power-of-two'):
            sparse_reference.solve(cells, cells, box_len=12., redshift=14.)


if __name__ == '__main__':
    unittest.main()
