import unittest
from unittest.mock import patch

from research.pc_transfer_emulator.fesc_validation import report


class MatchedScenarioTests(unittest.TestCase):
    def setUp(self):
        self.cases = {"fid_flat": {}, "fid_rising": {}}
        self.runs = [dict(seed=1, initial_density_sha256="a"*64, implementation_sha256="b"*64)
                     for _ in self.cases]
        self.rows = [dict(scenario=s, seed=1, z=8., source_sha256=str(i)*64,
                          capacity_sha256="c"*64, mean_source=.1*(i+1),
                          native_xHI_volume=.85, teacher_xHI_volume=.8-.1*i,
                          model_xHI_volume=.8-.1*i) for i,s in enumerate(self.cases)]

    def pair(self):
        with patch.object(report, "SCENARIOS", self.cases):
            report.check_pairing(self.rows, self.runs, [1], [8.])

    def test_parameter_changes_share_density_and_ic(self):
        self.pair()
        self.assertAlmostEqual(self.rows[-1]["teacher_xHI_volume_minus_fiducial"], -.1)
        self.assertAlmostEqual(self.rows[0]["mean_source_minus_fiducial"], 0.)
        self.rows[-1]["capacity_sha256"] = "d"*64
        with self.assertRaisesRegex(ValueError, "densities differ"):
            self.pair()

    def test_rejects_unchanged_source_series(self):
        self.rows[-1]["source_sha256"] = self.rows[0]["source_sha256"]
        with self.assertRaisesRegex(ValueError, "Duplicate native source history"):
            self.pair()
