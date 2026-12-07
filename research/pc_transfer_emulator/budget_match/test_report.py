import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from research.pc_transfer_emulator.budget_match import report, score, spectra


class ReportTests(unittest.TestCase):
    def test_budget_pairing_spectrum_and_seal(self):
        seed = 17
        epochs = (9., 7.5, 6.)
        c = np.linspace(.5, 1.5, 8**3).reshape(8, 8, 8)
        with TemporaryDirectory() as d:
            root = Path(d)
            folder = root / "scores" / f"seed{seed}"
            folder.mkdir(parents=True)
            for z, f in zip(epochs, (.95, .55, .01)):
                cases = {}
                for name, shift, budget in (("original_flat", 0., 1.), ("original_falling", -.01, 1.1),
                                            ("original_rising", .01, .8), ("matched_falling", 0., 1.),
                                            ("matched_rising", -.005, 1.)):
                    spec = spectra.spectra(np.full_like(c, f + shift), c)
                    cases[name] = dict(native_sha256=name, pc_relative_ledger=1e-18, mean_source=budget,
                                       spectra={"ES": spec, "PC": spec},
                                       es_xHI_volume=f+shift, pc_xHI_volume=f+shift,
                                       es_xHI_mass=f+shift, pc_xHI_mass=f+shift)
                    if name.startswith("matched_"):
                        orig = name.replace("matched_", "original_")
                        cases[name]["match"] = dict(original_archive_sha256=orig, target_archive_sha256="original_flat",
                                                    archive_sha256=name, source_shape_relative_l1=0.,
                                                    yield_factor=1.)
                path = folder / f"z{z:g}.json"
                row = dict(z=z, seed=seed, implementation_sha256="pc", shell_implementation_sha256="fft",
                           initial_density_sha256="ic", cases=cases)
                path.write_text(json.dumps(dict(**row, score_sha256=score._checksum(row))))
            result = report.report(root, (seed,), epochs)
            self.assertEqual(result["matched_native_coevals"], 6)
            self.assertEqual(result["power_crossings"], {"interpolated": 40})
            self.assertLess(result["z7_5_per_seed"][1]["delta_pc_xHI_volume"], 0)
            with (root / "reports" / "matched_power.csv").open() as f:
                for r in csv.DictReader(f):
                    self.assertAlmostEqual(float(r["rising_PC_over_ES"]), 1.)
            row["cases"]["matched_rising"]["mean_source"] = .9
            path.write_text(json.dumps(dict(**row, score_sha256=score._checksum(row))))
            with self.assertRaisesRegex(ValueError, "Budget"):
                report.report(root, (seed,), epochs)
            path.write_text(json.dumps(dict(**row, score_sha256="invalid")))
            with self.assertRaisesRegex(ValueError, "checksum"):
                report.report(root, (seed,), epochs)
