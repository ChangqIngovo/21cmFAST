import csv
import io
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from research.pc_analytic_emulator.late_campaign.neural_runtime import sampling_fit as fit
from . import paired, run, summary


class DiagnosticReplay(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample = {"seed": 88231, "redshift": 6.25}
        z = cls.sample["redshift"]
        rng = np.random.default_rng(1818)
        cap = rng.uniform(.6, 1.4, (8,)*3)
        s = cap * np.where(np.indices(cap.shape)[0] < 4, 2.3, .05)
        u = fit.experiment.local_bound(s, cap, z, fit.gadi.BOX)
        native = np.clip(u + .03*rng.normal(size=u.shape), 0., 1.)
        truth = np.where(rng.uniform(size=u.shape) > .5, .98*u, .05*u)
        cls.data = (native, s, cap, truth, None, None)
        cls.weights = fit.network.fit([(native, s, cap, z, u, truth)], epochs=1)
        baseline, reserve = fit.network.predict(cls.weights, native, s, cap, z, u, box_len=fit.gadi.BOX)
        archived = fit.experiment._score(fit.experiment.METHOD, fit.experiment.bounded_field(baseline,u),
                                         reserve, native, s, cap, truth, u, fit.gadi.BOX)
        stream = io.StringIO()
        writer = csv.DictWriter(stream, fieldnames=list(archived))
        writer.writeheader()
        writer.writerow(archived)
        stream.seek(0)
        cls.reference = next(csv.DictReader(stream))

    def score(self, ref):
        return run.score_epoch(self.weights, self.data, self.sample, ref, "development", fit, paired)

    def test_independent_production_replay_and_mass_projection(self):
        row, shells = self.score(self.reference)
        self.assertAlmostEqual(row["oracle_predicted_mass"], row["teacher_mass"], places=14)
        self.assertIsNone(row["oracle_relative_ledger"])
        self.assertIsNone(row["oracle_passed"])
        self.assertEqual(row["baseline_core_fn"], row["recovered_fn"] + row["persistent_fn"])
        self.assertEqual(row["oracle_core_fn"], row["new_fn"] + row["persistent_fn"])
        self.assertEqual(row["baseline_core_fp"], row["removed_fp"] + row["persistent_fp"])
        self.assertEqual(row["oracle_core_fp"], row["new_fp"] + row["persistent_fp"])
        self.assertEqual({s["arm"] for s in shells}, {"oracle", "baseline"})
        counts = {arm: sum(s["acceptance_band"] for s in shells if s["arm"] == arm)
                  for arm in ("baseline", "oracle")}
        self.assertGreater(counts["baseline"], 0)
        self.assertEqual(counts["baseline"], counts["oracle"])
        with TemporaryDirectory() as temp:
            path = Path(temp) / "rows.csv"
            run.write_csv(path, [row])
            with path.open(newline="") as stream:
                saved = next(csv.DictReader(stream))
            self.assertEqual(saved["oracle_passed"], "")
        result = summary.make_summary([row], {})
        self.assertEqual(result["subsets"]["development_late"]["snapshots"], 1)

    def test_refuses_changes_in_counts_mass_and_power(self):
        for name in ("core_fn", "predicted_mass", "low_k_defined", "passed"):
            with self.subTest(name=name):
                value = "True" if name == "passed" and self.reference[name] == "False" else "0"
                if name != "passed":
                    value = str(float(self.reference[name]) + .05) if name == "predicted_mass" else str(int(self.reference[name]) + 1)
                with self.assertRaisesRegex(ValueError, name):
                    self.score(dict(self.reference, **{name: value}))

    def test_rejects_duplicate_or_missing_baseline_epoch(self):
        ref = dict(seed=88231, z=6.25, role="development", dimension=128, input_kind="coeval", **self.reference)
        keys = {(88231,6.25)}
        with TemporaryDirectory() as temp:
            path = Path(temp) / "rows.csv"
            run.write_csv(path, [ref, dict(ref, method="native_es")])
            self.assertEqual(set(run.reference_rows(path, keys, "development")), keys)
            with self.assertRaises(ValueError):
                run.reference_rows(path, keys | {(88231,6.5)}, "development")
            run.write_csv(path, [ref, ref])
            with self.assertRaises(ValueError):
                run.reference_rows(path, keys, "development")
