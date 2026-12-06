import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from research.pc_transfer_emulator.causal_opaque import series
from research.pc_transfer_emulator.opacity_network import hybrid


class SeriesAuditTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        root = Path(self.tmp.name)
        self.args = SimpleNamespace(seed=17, method="opacity_relu_hybrid", native=root, output=root,
                                    reference=None, box=256., threads=1)
        self.identity = {"model_sha256": "frozen-model"}
        rng = np.random.default_rng(1)
        self.capacity = rng.uniform(.8, 1.2, size=(32, 32, 32))
        self.source = rng.uniform(.001, .002, size=self.capacity.shape)
        self.truth = 1. - self.source / self.capacity
        np.savez(root/"z10.npz", x=self.truth, s=self.source, c=self.capacity)
        self.path = root/"rows"/"z10.json"
        self.model_audit = {"signed_raw_ledger": -2.e-16, "local": True, "prefix": 32}
        self.teacher_audit = {"relative_photon_residual": 3.e-16, "escaped_photons": .0123,
                             "unresolved_photons": .00456}

    def run_series(self):
        with patch.object(hybrid, "predict", return_value=(self.truth, 0., self.model_audit)), \
                patch.object(series.packed_reference, "solve", return_value=(self.truth, self.teacher_audit)):
            series.run_series(self.args, [10.], {}, self.identity)
        return json.loads(self.path.read_text())

    def test_transport_ledgers_and_forward_time(self):
        row = self.run_series()
        self.assertTrue(row["strict_pass"])
        self.assertEqual(row["model_transport_audit"], self.model_audit)
        self.assertEqual(row["model_preprojection_signed_ledger"], -2.e-16)
        self.assertEqual(row["teacher_transport_audit"], self.teacher_audit)
        self.assertEqual(row["teacher_relative_ledger"], 3.e-16)
        self.assertGreaterEqual(row["relative_ledger"], 0.)
        self.assertGreaterEqual(row["teacher_forward_seconds"], 0.)
        self.assertGreaterEqual(row["model_forward_seconds"], 0.)

    def test_external_teacher_has_no_measured_ledger(self):
        self.args.reference = self.args.native
        np.savez(self.args.reference/"field_17_10.npz", x=self.truth, s=self.source,
                 c=self.capacity, t=self.truth)
        row = self.run_series()
        self.assertIsNone(row["teacher_relative_ledger"])
        self.assertIsNone(row["teacher_transport_audit"])
        self.assertIsNone(row["teacher_forward_seconds"])

    def test_transport_failure_survives_a_passing_final_field(self):
        self.model_audit["signed_raw_ledger"] = -2.e-10
        self.teacher_audit["relative_photon_residual"] = 3.e-10
        row = self.run_series()
        self.assertLessEqual(row["relative_ledger"], 1.e-10)
        self.assertFalse(row["strict_pass"])
        self.assertFalse(row["ledger_passed"])
        self.assertEqual(set(row["strict_failures"]), {"teacher_relative_ledger",
                                                     "model_preprojection_signed_ledger"})
        summary = json.loads((self.args.output/"summary.json").read_text())
        self.assertFalse(summary["all_epochs_passed"])
        self.assertEqual(summary["ledger_failures"], 1)

    def test_old_rows_resume_without_fabricating_audit(self):
        row = self.run_series()
        for key in ("teacher_transport_audit", "model_transport_audit", "teacher_relative_ledger",
                    "model_preprojection_signed_ledger", "teacher_forward_seconds", "model_forward_seconds"):
            del row[key]
        self.path.write_text(json.dumps(row))
        with patch.object(hybrid, "predict", side_effect=AssertionError("resumed an intact row")):
            series.run_series(self.args, [10.], {}, self.identity)
        self.assertEqual(json.loads(self.path.read_text()), row)
        for key, incorrect in (("seed", 18), ("z", 9.), ("model", "opaque_packed")):
            with self.subTest(key=key):
                self.path.write_text(json.dumps(dict(row, **{key: incorrect})))
                with self.assertRaisesRegex(ValueError, "Incompatible saved validation row"):
                    series.run_series(self.args, [10.], {}, self.identity)


if __name__ == "__main__":
    unittest.main()
