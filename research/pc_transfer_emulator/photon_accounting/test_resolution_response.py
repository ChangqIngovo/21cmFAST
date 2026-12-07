"""Check the spatial alignment and photon normalization of conservative rebinning."""

import unittest

import numpy as np

from research.pc_transfer_emulator.photon_accounting.resolution_response import (
    block_mean,
)


class ResolutionTests(unittest.TestCase):
    """Keep every source's contribution in its parent volume."""

    def test_local_blocks_and_global_photons(self):
        """Verify block membership and physical volume normalization separately."""
        source = np.arange(64, dtype="f4").reshape((4,) * 3)
        capacity = np.flip(1 + source, axis=0)
        coarse_s, coarse_c = (block_mean(a, 2) for a in (source, capacity))
        for idx in np.ndindex(2, 2, 2):
            cell = tuple(slice(2 * i, 2 * i + 2) for i in idx)
            assert coarse_s[idx] == source[cell].sum() / 8
            assert coarse_c[idx] == capacity[cell].sum() / 8
        assert coarse_s.sum() * 8 == source.sum()
        assert coarse_c.sum() * 8 == capacity.sum()

    def test_partial_blocks_rejected(self):
        """Require full coverage by equal-size cubes."""
        with np.testing.assert_raises(ValueError):
            block_mean(np.ones((8,) * 3), 3)
