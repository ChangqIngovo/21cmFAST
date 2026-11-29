import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from research.pc_analytic_emulator.late_campaign.neural_runtime import experiment as exp


class ExperimentTests(unittest.TestCase):
    def test_formal_scope_requires_declared_seeds_and_every_epoch(self):
        train = {s:exp.TRAIN_EPOCHS for s in exp.FULL_TRAIN}
        evaluation = {s:exp.EVAL_EPOCHS for s in exp.FULL_ROLES}
        self.assertEqual((len(exp.TRAIN_EPOCHS),len(exp.EVAL_EPOCHS)), (46,48))
        kwargs = dict(training=train, evaluation=evaluation, roles=exp.FULL_ROLES,
                      physics={"native_physics":"p", "native_extension_sha256":"x"},
                      model={k:{"shape":[128]*3} for k in ("field","budget")},
                      records=[{"dimension":128}], box=256., coeval=True, prespecified=True)
        self.assertTrue(exp._full_campaign(**kwargs))
        for changes in (dict(training={7:exp.TRAIN_EPOCHS}),dict(roles={**exp.FULL_ROLES,77021:"blind"}),
                        dict(evaluation={**evaluation,88241: exp.EVAL_EPOCHS-{6.275}}),
                        dict(evaluation={**evaluation,88231: exp.EVAL_EPOCHS-{6.325}}),
                        dict(training={**train,77011:exp.EVAL_EPOCHS}),
                        dict(records=[{"dimension":128},{"dimension":32}]),dict(coeval=False)):
            self.assertFalse(exp._full_campaign(**{**kwargs, **changes}))

    def test_periodic_component_count_and_size(self):
        field = np.zeros((8,)*3)
        self.assertEqual(exp._components(field), (0,0))
        field[0,1,1] = field[-1,1,1] = .91
        field[0,2,2] = .95
        field[3,3,3] = .9
        self.assertEqual(exp._components(field), (2,2))
        self.assertEqual(exp._components(np.ones_like(field)), (1,field.size))

    def test_empty_and_five_percent(self):
        cap = np.ones((32,)*3)
        t = np.random.default_rng(811).uniform(.1, .8, cap.shape)
        for factor, ok in ((1.01, True), (1.03, False)):
            pred = factor*t
            reserve = np.sum(cap*pred)
            m = exp._score(exp.METHOD, pred, reserve, t, cap, cap, t, cap, 256.)
            self.assertEqual(m["passed"], ok and abs(m["signed_mass_error"]) <= .005)
            self.assertEqual(m["all_raw_low_k_within_five_percent"], ok)
            self.assertTrue(m["all_normalized_low_k_within_five_percent"])
        zero = np.zeros_like(t)
        empty = exp._score(exp.METHOD, zero, 0., zero, cap, cap, zero, cap, 256., include_shells=True)
        self.assertIsNone(empty["all_raw_low_k_within_five_percent"])
        self.assertIsNone(empty["joint_power_mass_feasible"])
        self.assertTrue(empty["passed"])
        self.assertTrue(all(row["signed_error"] is None and row["mass_normalized_signed_error"] is None
                            for row in empty["spectral_shells"]))
        wrong = zero.copy()
        wrong[0, 1, 0] = .91
        missed = exp._score(exp.METHOD, wrong, .91, zero, cap, cap, zero, cap, 256.)
        self.assertFalse(missed["passed"])
        self.assertIn("endpoint", missed["failed_checks"])
        self.assertIn("core_precision_recall", missed["failed_checks"])
        depleted = .94 * t
        infeasible = exp._score(exp.METHOD, depleted, np.sum(cap*depleted), t, cap, cap, t, cap, 256.)
        self.assertFalse(infeasible["joint_power_mass_feasible"])

    def test_no_ledger_is_unqualified_and_missing_shells_fail(self):
        rng = np.random.default_rng(21)
        t = rng.uniform(.15, .99, (8,)*3)
        cap = np.ones_like(t)
        baseline = exp._score("native_es", t, None, t, cap, cap, t, cap, 256.)
        self.assertIsNone(baseline["passed"])
        self.assertIn("raw_low_k", baseline["failed_checks"])
        self.assertIsNone(baseline["ledger_passed"])
        with self.assertRaisesRegex(ValueError, "reserve"):
            exp._score(exp.METHOD, t, None, t, cap, cap, t, cap, 256.)

    def test_freeze_before_evaluation_and_resume(self):
        from research.pc_analytic_emulator.late_campaign.neural_runtime import network

        rng = np.random.default_rng(13)
        cap = rng.uniform(.5, 1.5, (32,)*3)
        neutral = np.ones_like(cap)
        source = np.zeros_like(cap)
        def record(s):
            return dict(seed=s, redshift=8., initial_conditions_sha256=f"test-{s}")
        def fake_fit(samples, **options):
            self.assertEqual(len(list(samples())), 1)
            return {"weights": [1.]}
        def fake_predict(model, x, photons, atoms, z, upper, *, box_len):
            self.assertTrue(np.array_equal(x, neutral))
            return x, 0.
        with TemporaryDirectory() as temp:
            out = Path(temp)
            def arrays(row):
                if row["seed"] > 1:
                    self.assertTrue((out / "model.json").is_file())
                return neutral, source, cap, neutral, None, None
            train, evaluation = [record(1)], [record(2), record(3)]
            kwargs = dict(expected_eval={2:[8.], 3:[8.]}, expected_train={1:[8.]},
                          seed_roles={2:"development", 3:"blind"})
            with patch.object(network, "fit", side_effect=fake_fit) as fit, patch.object(
                    network, "predict", side_effect=fake_predict) as predict:
                report = exp.run(train, evaluation, arrays, out, **kwargs)
                self.assertTrue(report["methods"][exp.METHOD]["strict_pass"])
                self.assertIsNone(report["passed_full_history_with_blind"])
                self.assertEqual(report["neural_by_role"]["blind"]["evaluated_snapshots"], 1)
                self.assertEqual(fit.call_count, 1)
                self.assertEqual(predict.call_count, 2)
                self.assertEqual(set(report["methods"]), {exp.METHOD, "native_es"})
                with (out/"shells.csv").open() as stream:
                    bins = [r for r in csv.DictReader(stream) if r["acceptance_band"]=="True"
                            and r["method"]==exp.METHOD and r["seed"]=="3"]
                self.assertEqual(len(bins), 8)
                self.assertTrue(all(int(r["modes"]) > 0 and float(r["k_cMpc_inv"]) > 0
                                    and abs(float(r["signed_error"])) < 1.e-12
                                    and abs(float(r["mass_normalized_signed_error"])) < 1.e-12 for r in bins))
                (out / "summary.json").unlink()
                exp.run(train, evaluation, arrays, out, **kwargs)
                self.assertEqual(fit.call_count, 1)
                (out / "summary.json").unlink()
                model = json.loads((out / "model.json").read_text())
                model["weights"][0] = .02
                (out / "model.json").write_text(json.dumps(model))
                with self.assertRaisesRegex(ValueError, "weights"):
                    exp.run(train, evaluation, arrays, out, **kwargs)
            with self.assertRaisesRegex(ValueError, "initial conditions"):
                exp.run(train, [dict(record(2), initial_conditions_sha256="test-1")],
                        arrays, out, seed_roles={2:"development"})
