import unittest

import numpy as np

from research.pc_analytic import packed_reference
from research.pc_transfer_emulator.redshift_training.collect import correction, sample_fields


class InteractionTests(unittest.TestCase):
    def test_teacher_and_sample_replay_across_threads(self):
        rng = np.random.default_rng(103)
        c = rng.uniform(.5, 1.1, (8,)*3)
        s = rng.uniform(0, 2, c.shape)
        ref, _ = packed_reference.solve(s, c, box_len=.01, redshift=6.5)
        args = dict(box=.01, z=6.5, seed=34791)
        one, a = sample_fields(s, c, threads=1, **args)
        many, b = sample_fields(s, c, threads=4, **args)
        np.testing.assert_array_equal(one, ref)
        np.testing.assert_array_equal(many, ref)
        for key in a:
            np.testing.assert_array_equal(a[key], b[key])
        self.assertLess(len(a["t"]), a["eligible"])
        self.assertEqual(len(np.unique(a["priority"])), len(a["t"]))

    def test_no_emission_and_response_limits(self):
        c = np.ones((8,)*3)
        _, samples = sample_fields(0*c, c, box=256., z=20., seed=1, threads=1)
        self.assertEqual(samples["eligible"], 0)
        self.assertEqual(len(samples["t"]), 0)
        t = np.array([0., 1.e-15, .7, 1.])
        y = correction(t)
        np.testing.assert_allclose(y[:2], .5, atol=5.e-16, rtol=0.)
        np.testing.assert_allclose(t - t*t*y, np.log1p(t), atol=1.e-15, rtol=1.e-15)


if __name__ == "__main__":
    unittest.main()
