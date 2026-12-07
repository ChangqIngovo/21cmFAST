import csv
import hashlib
import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from research.pc_analytic_emulator.late_campaign.island_runtime.correction_power import (
    assess_rows, five_percent, rescore,
)


def example(**changes):
    row = dict(seed=1234, z=6.375, method="correction", teacher_mass=.01, predicted_mass=.011,
               low_k_defined=8, low_k_undefined=0, normalized_low_k_defined=8,
               worst_low_k_fractional_error=.05, worst_normalized_low_k_fractional_error=.02,
               all_raw_low_k_within_one_percent=False)
    return dict(row, **changes)


class CorrectionPowerTest(unittest.TestCase):
    def test_closed_threshold_and_independent_spectra(self):
        self.assertEqual(five_percent(example()), (True, True))
        self.assertEqual(five_percent(example(worst_low_k_fractional_error=math.nextafter(.05, 1.))), (False, True))
        self.assertEqual(five_percent(example(worst_normalized_low_k_fractional_error=.07)), (True, False))

    def test_missing_shells_and_endpoints(self):
        self.assertEqual(five_percent(example(low_k_defined=7, low_k_undefined=1)), (False, False))
        self.assertEqual(five_percent(example(normalized_low_k_defined=7)), (True, False))
        self.assertEqual(five_percent(example(worst_low_k_fractional_error=float("nan"))), (False, True))
        self.assertEqual(five_percent(example(worst_normalized_low_k_fractional_error="")), (True, False))
        self.assertEqual(five_percent(example(predicted_mass=0.)), (False, False))
        self.assertEqual(five_percent(example(teacher_mass=0.)), (None, None))

    def test_replay_uses_maxima_and_counts_paired_epochs(self):
        rows = [example(), example(z=6.4, worst_low_k_fractional_error=.06),
                example(z=6., teacher_mass=0., predicted_mass=0.)]
        report = assess_rows(rows + [dict(row, method="other") for row in rows])
        m = report["methods"]["correction"]
        self.assertEqual((m["eligible"], m["raw_passed"], m["normalized_passed"], m["both_passed"],
                          m["excluded_zero_teacher"]), (2, 1, 2, 1, 1))
        self.assertEqual(m["seeds"][1234]["failed_raw_z"], [6.4])
        self.assertEqual(m["seeds"][1234]["zero_teacher_z"], [6.])
        for invalid in (rows + [dict(rows[0], method="other")], rows + rows[:1]):
            with self.assertRaises(ValueError):
                assess_rows(invalid)

    def test_rescore_preserves_receipt_and_validates_coverage(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            row = example()
            with (root / "rows.csv").open("w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=list(row))
                writer.writeheader()
                writer.writerow(row)
            summary = dict(complete=True, methods={"correction": {}}, evaluation_epochs={"1234":[6.375]})
            summary_path, seal = root / "summary.json", root / "outputs.json"
            summary_path.write_text(json.dumps(summary))
            hashes = {name:hashlib.sha256((root / name).read_bytes()).hexdigest()
                      for name in ("summary.json", "rows.csv")}
            seal.write_text(json.dumps(dict(outputs=hashes)))
            result = rescore(root)
            self.assertEqual(result, root/"power_5pct.json")
            self.assertEqual(json.loads(result.read_text())["methods"]["correction"]["both_passed"], 1)
            self.assertEqual(json.loads(seal.read_text())["outputs"], hashes)
            first = result.read_bytes()
            summary["evaluation_epochs"]["1234"].append(6.)
            summary_path.write_text(json.dumps(summary))
            with self.assertRaisesRegex(ValueError, "checksum"):
                rescore(root)
            seal.unlink()
            with self.assertRaisesRegex(ValueError, "coverage"):
                rescore(root)
            self.assertEqual(result.read_bytes(), first)
