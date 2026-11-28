"""Exercise the final N128 decision with independent seed and epoch identities."""
import copy
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest

from research.pc_analytic_emulator.late_campaign import report


def snapshot(z, baseline):
    # Include the observed v2 regression near the end of reionization.
    sat = z <= 6.
    mass = 0. if sat else .0511341462951289
    volume = 0. if sat else .06981547926276185
    source = {"dimension": 128, "box_len_cMpc": 256., "phase": "late" if sat else "active_or_early",
              "teacher_saturated": sat, "teacher_xHI_mass": mass, "teacher_xHI_volume": volume,
              "prediction_xHI_mass": mass, "prediction_xHI_volume": volume, "false_saturation": False,
              "missed_saturation": False, "MAE": 0., "phase_disagreement": 0., "low_k_residual_rms": 0.}
    if z == 6. and baseline:
        source.update(prediction_xHI_mass=4.1166987e-5, prediction_xHI_volume=6.907246e-5,
                      missed_saturation=True, MAE=6.907246e-5)
    if z == 6.5:
        residual = -.1613967 if baseline else -.002
        source.update(MAE=.01308651 if baseline else .003,
                      phase_disagreement=.012 if baseline else .002,
                      low_k_residual_rms=.007 if baseline else .0008,
                      bands={"previous_physical_band":{"shells":[
                          {"shell":s, "signed_error":residual/s} for s in range(1,9)]}})
    return source


class DecisionTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "reports").mkdir()
        self.splits = {"train": [11, 12], "validation": [21, 22],
                       "blind": [31, 32], "regression": [95417]}
        self.z = [20., 7., 6.5, 6., 3.]
        self.reg_z = [20., 6.5, 6., 3.]
        self.save("protocol.json", dict(dimension=128, box_len=256, splits=self.splits,
                  redshifts=self.z, diagnosed_seed_grid=self.reg_z))
        rows = [dict(seed=seed, redshift=z, split=split)
                for split, seeds in self.splits.items() for seed in seeds
                for z in (self.reg_z if split == "regression" else self.z)]
        self.save("manifest.json", dict(records=rows, dimension=128, box_len=256.,
                  protocol_sha256=report.digest(self.root / "protocol.json")))
        self.save("candidate.json", dict(design_sha256="frozen-design", box_len=256., dimension=128,
                  manifest_sha256=report.digest(self.root / "manifest.json")))
        measures = {"active_shells_by_band": {"previous_physical_band": {"above_one_percent": 0}},
                    "diagnostic_every_active_shell_to_half_nyquist": False}
        for split in report.SPLITS:
            snapshots = [dict(seed=r["seed"], redshift=r["redshift"],
                              candidate=snapshot(r["redshift"], False), baseline=snapshot(r["redshift"], True))
                         for r in rows if r["split"] == split]
            self.save(f"reports/{split}.json", dict(passed=True, split=split, snapshots=snapshots,
                      expected_coverage_verified=True, frozen_before_scoring=True, teacher_calls_in_inference=0,
                      manifest_sha256=report.digest(self.root / "manifest.json"),
                      model_sha256=report.digest(self.root / "candidate.json"), design_sha256="frozen-design",
                      candidate=measures, baseline=measures, late_structure_by_seed={}))

    def save(self, name, obj):
        (self.root / name).write_text(json.dumps(obj))

    def test_success_and_measured_failure(self):
        result = report.summarize(self.root)
        self.assertTrue(result["complete"] and result["passed"])
        self.assertEqual(result["splits"]["regression"]["snapshots"], len(self.reg_z))
        self.assertEqual(result["splits"]["blind"]["snapshots"], 2*len(self.z))
        self.assertFalse(result["splits"]["blind"]["every_active_shell_to_half_nyquist"])
        path = "reports/blind.json"
        self.save(path, dict(report.read(self.root / path), passed=False))
        result = report.summarize(self.root)
        self.assertTrue(result["complete"])
        self.assertFalse(result["passed"])
        self.assertEqual(result["splits"]["blind"]["status"], "failed")

    def test_diagnosed_regression_cannot_pass_on_averages(self):
        path = "reports/regression.json"
        original = report.read(self.root / path)
        targeted = report.summarize(self.root)["splits"]["regression"]["diagnosed_cases"]
        self.assertTrue(targeted["passed"])
        self.assertEqual(targeted["z6_endpoint"]["candidate"]["matched_saturated_snapshots"], 1)
        self.assertEqual(targeted["z6_endpoint"]["baseline"]["matched_saturated_snapshots"], 0)
        base = next(r["baseline"] for r in original["snapshots"] if r["redshift"] == 6.5)
        changes = [(6.5, k, base[k]) for k in ("MAE", "low_k_residual_rms")]
        changes.extend([(6.5, "phase_disagreement", base["phase_disagreement"] + 1.e-12),
                        (6., "prediction_xHI_mass", 1.e-12), (6., "missed_saturation", True),
                        (6., "teacher_saturated", False)])
        for z, key, value in changes:
            with self.subTest(z=z, key=key):
                failed = copy.deepcopy(original)
                next(r["candidate"] for r in failed["snapshots"] if r["redshift"] == z)[key] = value
                self.save(path, failed)
                result = report.summarize(self.root)
                self.assertTrue(result["complete"])
                self.assertFalse(result["passed"])
                self.assertFalse(result["splits"]["regression"]["diagnosed_cases"]["passed"])
        for last_id, error, passed in ((8, .01, True), (8, .010001, False),
                                       (8, None, False), (7, 0., False)):
            with self.subTest(last_id=last_id, error=error):
                fixture = copy.deepcopy(original)
                candidate = next(r["candidate"] for r in fixture["snapshots"] if r["redshift"] == 6.5)
                candidate["phase_disagreement"] = base["phase_disagreement"]
                shells = candidate["bands"]["previous_physical_band"]["shells"]
                shells[-1] = {"shell": last_id, "signed_error": error}
                self.save(path, fixture)
                result = report.summarize(self.root)
                self.assertEqual(result["passed"], passed)
                s = result["splits"]["regression"]["diagnosed_cases"]["z6p5_structure"]
                self.assertTrue(s["phase_disagreement"]["passed"])
                self.assertEqual(s["original_active_shells"]["passed"], passed)

    def test_incomplete_and_stale_success_overwritten(self):
        script = str(Path(report.__file__).resolve())
        command = [sys.executable, script, "--root", str(self.root)]
        decision = self.root / "reports/decision.json"
        self.assertEqual(subprocess.run(command, capture_output=True).returncode, 0)
        self.assertTrue(report.read(decision)["passed"])
        (self.root / "reports/validation.json").unlink()
        self.assertEqual(subprocess.run(command, capture_output=True).returncode, 2)
        summary = report.read(decision)
        self.assertFalse(summary["complete"] or summary["passed"])
        self.assertEqual(summary["splits"]["validation"]["status"], "missing")
        self.save("candidate.json", dict(report.read(self.root / "candidate.json"), modified=True))
        self.assertEqual(subprocess.run(command, capture_output=True).returncode, 2)
        self.assertFalse(report.read(decision)["passed"])
        self.assertIn("Unmatched", report.read(decision)["error"])

    def test_incompatible_scoring_report(self):
        path = "reports/blind.json"
        original = report.read(self.root / path)
        rows = original["snapshots"]
        wrong_row = dict(rows[0], candidate=dict(dimension=32, box_len_cMpc=256))
        wrong_epoch = dict(rows[0], redshift=12.25)
        wrong_seed = dict(rows[0], seed=95417)
        for change in (dict(snapshots=rows[1:]), dict(snapshots=rows+[rows[0]]),
                       dict(snapshots=[wrong_epoch,*rows[1:]]), dict(snapshots=[wrong_seed,*rows[1:]]),
                       dict(snapshots=[wrong_row,*rows[1:]]), dict(expected_coverage_verified=False),
                       dict(split="regression"), dict(teacher_calls_in_inference=1), dict(model_sha256="stale"),
                       dict(manifest_sha256="stale"), dict(design_sha256="stale"),
                       dict(frozen_before_scoring=False)):
            with self.subTest(field=list(change)):
                self.save(path, dict(original, **change))
                with self.assertRaises(ValueError):
                    report.summarize(self.root)


if __name__ == "__main__":
    unittest.main()
