import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from . import report
from .protocol import METHOD, MODEL_SHA256


COMMIT = "1" * 40


class ReportTest(unittest.TestCase):
    def setUp(self):
        scratch = TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.root = Path(scratch.name)
        self.seed = 77021
        self.zs = (6.25, 6.)
        for key, value in (("seeds", (self.seed, 1234)), ("redshifts", self.zs)):
            context = patch.object(report, key, return_value=value)
            context.start()
            self.addCleanup(context.stop)
        self.folder = self.root / "reports" / METHOD / COMMIT / f"seed{self.seed}"
        (self.folder / "rows").mkdir(parents=True)
        self.config = dict(seed=self.seed, method=METHOD, model_sha256=MODEL_SHA256, reference="packed",
                           box=256, epochs=list(self.zs), implementation_sha256="b" * 64)
        self.put("configuration.json", self.config)

    def put(self, name, value):
        (self.folder / name).write_text(json.dumps(value))

    def row(self, z, **kwargs):
        high = int(z == 6.25)
        values = dict(seed=self.seed, z=z, model=METHOD, configuration=MODEL_SHA256,
                      input_sha256={"native": "a" * 64, "reference": None},
                      MAE=0., teacher_mass=.04 * high, predicted_mass=.04 * high,
                      signed_mass_error=0., relative_ledger=1e-16,
                      model_preprojection_signed_ledger=-1e-15, teacher_relative_ledger=2e-16,
                      core_teacher=high, core_predicted=high, core_tp=high, core_fp=0, core_fn=0,
                      core_precision=1. if high else None, core_recall=1. if high else None,
                      low_k_defined=8 * high, low_k_undefined=0 if high else 8, normalized_low_k_defined=8 * high,
                      worst_low_k_fractional_error=.001 if high else None,
                      worst_normalized_low_k_fractional_error=.002 if high else None,
                      strict_pass=True, strict_failures=[])
        values.update(kwargs)
        values.setdefault("teacher_transport_audit", dict(complete=True, directions=96, exposure_steps=32,
                                                        grid_side=128, box_len_cMpc=256, redshift=z,
                                                        relative_photon_residual=values["teacher_relative_ledger"]))
        self.put(f"rows/z{z:g}.json", values)

    def test_missing_partial_complete(self):
        self.row(6.25, model_forward_seconds=2., teacher_forward_seconds=5.)
        self.assertEqual(report.report(self.root, COMMIT), 2)
        dest = self.root / "campaigns" / COMMIT
        with (dest / "per_epoch.csv").open() as f:
            epochs = list(csv.DictReader(f))
        self.assertEqual(len(epochs), 4)
        self.assertEqual([r["status"] for r in epochs], ["passed", "missing", "missing", "missing"])
        self.row(6.)
        info, _ = report.read_seed(self.root, COMMIT, self.seed)
        self.assertEqual(info["status"], "awaiting_summary")
        self.put("summary.json", dict(epochs=2, passed_epochs=2, all_epochs_passed=True))
        info, _ = report.read_seed(self.root, COMMIT, self.seed)
        self.assertTrue(report.seed_finished(self.root, COMMIT, self.seed))
        self.assertEqual(info["status"], "passed")
        self.assertEqual(info["max_abs_model_preprojection_signed_ledger"], 1e-15)
        self.assertEqual(info["timed_pairs"], 1)
        self.assertEqual(info["teacher_to_model_forward_time_ratio"], 2.5)

    def test_scientific_failure_not_requeued(self):
        self.row(6.25, strict_pass=False, strict_failures=["teacher_relative_ledger"],
                 teacher_relative_ledger=.01)
        self.row(6.)
        self.put("summary.json", dict(epochs=2, passed_epochs=1, all_epochs_passed=False))
        self.assertTrue(report.seed_finished(self.root, COMMIT, self.seed))
        self.assertEqual(report.report(self.root, COMMIT), 1)
        summary = json.loads((self.root / "campaigns" / COMMIT / "summary.json").read_text())
        self.assertEqual(summary["metrics"]["failed"], 1)
        self.assertEqual(summary["metrics"]["missing"], 2)
        self.assertFalse(summary["complete"])
        self.assertEqual(summary["seed_groups"]["control"]["completed_seeds"], 1)
        self.assertEqual(summary["seed_groups"]["independent"]["missing"], 2)
        self.assertEqual(summary["control_77021_z6_25"]["prior_teacher_high_cells"], 5494)

    def test_invalid_rows_cannot_pass(self):
        self.row(6.)
        self.put("summary.json", dict(epochs=2, passed_epochs=2, all_epochs_passed=True))
        for bad in ({"configuration": "c" * 64}, {"teacher_relative_ledger": None},
                    {"core_fn": 1}, {"model_preprojection_signed_ledger": .02},
                    {"teacher_transport_audit": {"grid_side": 32}}, {"low_k_defined": 2},
                    {"worst_normalized_low_k_fractional_error": None}):
            with self.subTest(bad=bad):
                self.row(6.25, **bad)
                info, _ = report.read_seed(self.root, COMMIT, self.seed)
                self.assertEqual(info["status"], "invalid")
                self.assertEqual(info["invalid"], 1)
                self.assertFalse(info["complete"])
        self.row(6.25)
        self.put("rows/z6.250.json", {})
        self.assertFalse(report.seed_finished(self.root, COMMIT, self.seed))

    def test_malformed_or_mismatched_configuration(self):
        self.row(6.25)
        self.put("configuration.json", dict(self.config, epochs=[6., 6.]))
        self.assertEqual(report.read_seed(self.root, COMMIT, self.seed)[0]["invalid"], 1)
        (self.folder / "configuration.json").write_text("{")
        self.assertEqual(report.read_seed(self.root, COMMIT, self.seed)[0]["status"], "invalid")
