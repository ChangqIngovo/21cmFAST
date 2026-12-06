import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from research.pc_transfer_emulator.fesc_validation import evaluate


class EvaluationTests(unittest.TestCase):
    def test_shared_native_time_is_counted_once_per_history(self):
        rows = [dict(teacher_forward_seconds=2., model_forward_seconds=1.),
                dict(teacher_forward_seconds=4., model_forward_seconds=3.)]
        times = evaluate.measured_times(rows, 10.)
        self.assertEqual(times["teacher_total_seconds"], 16.)
        self.assertEqual(times["model_total_seconds"], 14.)
        with self.assertRaises(ValueError):
            evaluate.measured_times(rows, float("nan"))

    def test_row_cannot_be_reused_at_different_parameter_point(self):
        receipt = dict(array_sha256={"x": "x", "s": "s", "c": "c"}, archive_sha256="n")
        identity = dict(scenario="fiducial", initial_density_sha256="i", implementation_sha256="v")
        row = dict(**identity, array_sha256=receipt["array_sha256"], input_sha256={"native": "n"},
                   native_xHI_volume=.4, teacher_xHI_volume=.3, model_xHI_volume=.3, mean_source=.6,
                   teacher_forward_seconds=4., model_forward_seconds=3.)
        with patch.object(evaluate.validation, "_score_row", return_value={"status": "passed"}):
            self.assertEqual(evaluate.validate_row(row, 1, 8, identity, receipt)["status"], "passed")
            with self.assertRaisesRegex(ValueError, "scenario"):
                evaluate.validate_row(row, 1, 8, dict(identity, scenario="high"), receipt)
            with self.assertRaisesRegex(ValueError, "Native input"):
                evaluate.validate_row(row, 1, 8, identity, dict(receipt, archive_sha256="changed"))

    def test_refuses_unverified_model_before_reading_native(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp)
            model = p / "wrong.json"
            model.write_text("{}")
            with self.assertRaisesRegex(ValueError, "pinned late"):
                evaluate.evaluate(p, model, p / "out", next(iter(evaluate.SCENARIOS)),
                                  next(iter(evaluate.SEEDS)), 1)
            self.assertFalse((p / "out").exists())
