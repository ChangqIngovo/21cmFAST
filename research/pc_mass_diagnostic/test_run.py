import csv
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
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

    def test_pbs_script_path_writes_and_reuses_reports(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            checkout = Path(fit.__file__).resolve().parents[4]
            frozen = root / "code"
            science = Path("research/pc_analytic_emulator")
            for path in (checkout / science).rglob("*"):
                if path.suffix not in {".py", ".cpp", ".h"}:
                    continue
                dest = frozen / path.relative_to(checkout)
                dest.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(path, dest)
            # The real frozen runtime prepends island_runtime, which has another summary.py.
            # Substitute only the archived input access and sizes for the two tiny fields.
            source = frozen / Path(fit.__file__).relative_to(checkout)
            with source.open("a") as stream:
                stream.write("""
BASE_SEEDS = (77011,)
IN_SAMPLE_Z = (6.25,)
gadi.EVAL_EPOCHS = [6.25]
def inputs_for(root, baseline, size):
    assert size == 12
    train, dev = ([dict(seed=s, redshift=6.25)] for s in (BASE_SEEDS[0], DEV_SEED))
    return archive.read(root / "fits/n12/inputs.json"), train, dev, None
def load(row):
    with np.load(CODE_ROOT.parent / "field.npz") as data:
        return tuple(data[k] for k in gadi.TRAIN_ARRAYS) + (None, None)
def verify_cache(row):
    assert row["seed"] == BASE_SEEDS[0]
""")
            release = root / "release"
            package = release / "research/pc_mass_diagnostic"
            package.mkdir(parents=True)
            for name in ("run.py", "paired.py", "summary.py"):
                shutil.copyfile(Path(__file__).with_name(name), package/name)
            with (package / "summary.py").open("a") as stream:
                stream.write("\n# Distinguish this frozen release from the checkout used by the test.\n")
            np.savez(root/"field.npz", **dict(zip(fit.gadi.TRAIN_ARRAYS, self.data[:4])))
            folder = root / "fits/n12"
            folder.mkdir(parents=True)
            manifest = dict(train_seeds=[77011], training_code_sha256="fixture", physics_identity="fixture",
                            source_code_sha256="fixture", parent_protocol_sha256="fixture")
            fit.archive.freeze(folder/"inputs.json", manifest)
            origin = dict(train_seeds=[77011], training_code_sha256="fixture", physics_identity="fixture",
                          fit_options={})
            fit.archive.freeze(folder/"model.json", dict(self.weights, training_provenance=origin,
                                                        weights_sha256=fit.experiment._digest(self.weights)))
            for seed, role, filename in ((88231, "development", "rows.csv"), (77011, "in_sample", "training_late.csv")):
                run.write_csv(folder/filename, [dict(seed=seed, z=6.25, role=role, dimension=128,
                                                     input_kind="coeval", **self.reference)])
            (folder/"shells.csv").write_text("fixture")
            fit.archive.freeze(folder/"summary.json", {})
            fit.archive.freeze(folder/"outputs.json", fit.output_receipt(folder))
            (root/"jobs").mkdir()
            (root/"jobs/fit_12.sha256").write_text(f"{fit.archive.digest(folder/'outputs.json')}  fits/n12/outputs.json\n")

            out = root / "diagnostics/teacher_mass_n12"
            cmd = [sys.executable, str(package/"run.py"), "--root", str(root), "--baseline-root", str(root),
                   "--output", str(out)]
            env = dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, (frozen, release, checkout))))
            def invoke():
                proc = subprocess.run(cmd, env=env, cwd=root, capture_output=True, text=True)
                self.assertEqual(proc.returncode, 0, proc.stdout + proc.stderr)
                return proc.stdout

            self.assertIn("Published", invoke())
            summary_data = json.loads((out/"summary.json").read_text())
            self.assertEqual(summary_data["subsets"]["development_late"]["snapshots"], 1)
            self.assertEqual(summary_data["subsets"]["in_sample_fixed_late"]["snapshots"], 1)
            self.assertEqual(summary_data["provenance"]["diagnostic_sources_sha256"]["summary.py"],
                             fit.archive.digest(package/"summary.py"))
            receipt = json.loads((out/"outputs.json").read_text())
            self.assertEqual(receipt["outputs"], {name: fit.archive.digest(out/name) for name in run.REPORTS})
            self.assertIn("Verified existing diagnostic", invoke())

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
