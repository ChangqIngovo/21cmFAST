import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

from research.pc_transfer_emulator.gadi_campaign.protocol import METHOD
from research.pc_transfer_emulator.redshift_training import report


class PairedReportTest(TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        root = Path(work.name)
        self.fits, self.evaluation, self.output = (root / name for name in ("fits", "evaluation", "reports"))
        self.seed, self.epochs = 105242, (6.25, 6., 5.)
        self.digests = {}
        arms = {}
        for arm in report.ARMS:
            model = self.fits / arm / "model.json"
            self.put(model, {"train_seed": 34791, "samples": 54888, "train_epochs": [7.] if arm == "late" else [20.]})
            self.digests[arm] = hashlib.sha256(model.read_bytes()).hexdigest()
            arms[arm] = {"interactions": 54888, "model_sha256": self.digests[arm]}
        self.put(self.fits / "training.json",
                 {"arms": arms, "design": {"interaction_budget": 54888, "train_seed": 34791}})
        self.folder = self.evaluation / f"seed{self.seed}"
        self.put(self.folder / "complete.json", dict(seed=self.seed, redshifts=list(self.epochs),
                 model_sha256=self.digests, implementation_sha256="f" * 64))
        for z in self.epochs:
            signal = z != 5.
            tiny = z == 6.
            mass = 4e-21 if tiny else .04 if signal else 0.
            pair = dict(seed=self.seed, z=z, native_sha256="a" * 64, implementation_sha256="f" * 64, arms={})
            for arm in report.ARMS:
                missed = arm == "late" and tiny
                core = int(signal and not tiny)
                power = None if not signal else False if missed else True
                pair["arms"][arm] = dict(seed=self.seed, z=z, model=METHOD, configuration=self.digests[arm],
                    input_sha256={"native": pair["native_sha256"], "reference": None},
                    MAE=mass if missed else 0., native_MAE=.05, teacher_mass=mass,
                    predicted_mass=0. if missed else mass, signed_mass_error=-mass if missed else 0.,
                    core_teacher=core, core_predicted=core, core_tp=core, core_fp=0, core_fn=0,
                    core_precision=1. if core else None, core_recall=1. if core else None,
                    low_k_defined=8*signal, normalized_low_k_defined=8*(signal and not missed),
                    low_k_undefined=8*(not signal), worst_low_k_fractional_error=1. if missed else 0. if signal else None,
                    worst_normalized_low_k_fractional_error=0. if signal and not missed else None,
                    low_k_spectral_status="defined" if signal and not missed else "undefined",
                    both_power_pass=power, relative_ledger=1e-17, model_preprojection_signed_ledger=-1e-17,
                    teacher_relative_ledger=2e-17, strict_pass=not missed,
                    strict_failures=["endpoint", "raw_low_k", "normalized_low_k"] if missed else [],
                    teacher_transport_audit=dict(complete=True, directions=96, exposure_steps=32, grid_side=128,
                                                 box_len_cMpc=256, redshift=z, relative_photon_residual=2e-17))
            self.put(self.folder / f"z{z:g}.json", pair)

    @staticmethod
    def put(path, data):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(data))

    def run_report(self):
        with patch.object(report, "seeds", return_value=(self.seed,)), patch.object(report, "redshifts", return_value=self.epochs):
            return report.report(self.evaluation, self.fits, self.output)

    def test_reports_only_defined_signal_and_counts_endpoint(self):
        stats = self.run_report()["statistics"]
        self.assertEqual(stats["snapshot_pairs"], 3)
        self.assertEqual(stats["late_signal_epochs"], 2)
        self.assertEqual(stats["late_both_power_pass_5pct"], 1)
        self.assertEqual(stats["late_false_saturations"], 1)
        self.assertEqual(stats["full_false_saturations"], 0)
        self.assertEqual(stats["strict_pass_only_full"], 1)
        self.assertLess(stats["mean_MAE_full_minus_late"], 0)
        self.assertTrue((self.output / "per_redshift.csv").is_file())

    def test_rejects_cross_arm_native_mismatch(self):
        path = self.folder / "z6.json"
        pair = json.loads(path.read_text())
        pair["arms"]["full"]["input_sha256"]["native"] = "b" * 64
        self.put(path, pair)
        with self.assertRaisesRegex(ValueError, "Native input"):
            self.run_report()
        self.assertFalse(self.output.exists())

    def test_rejects_stale_model_bytes(self):
        with (self.fits / "full/model.json").open("a") as stream:
            stream.write("\n")
        with self.assertRaisesRegex(ValueError, "Training manifest"):
            self.run_report()
