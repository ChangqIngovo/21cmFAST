"""Verify paired coverage, fit provenance and undefined-score handling in the sampling comparison."""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from . import sampling_compare as compare


def row(seed, z, role, size):
    positive = z >= 6.1
    fn = (1 if size == 3 else 0) if positive else 0
    # The positive teacher mask is the same for every fit.
    tp, fn = (20-fn, fn) if positive else (0,0)
    return dict(seed=seed, z=z, role=role, method="native_neural", dimension=128, input_kind="coeval",
                native_MAE=.04, teacher_mass=.01 if positive else 0,
                predicted_mass=.01 + .03/size if positive else 0, MAE=.1/size,
                teacher_components=int(positive), core_teacher=tp+fn, core_tp=tp,
                core_fp=2 if positive else 0, core_fn=fn, core_predicted=tp+2 if positive else 0,
                low_k_defined=8 if positive else 0, normalized_low_k_defined=8 if positive else 0,
                low_k_spectral_status="defined" if positive else "zero_teacher_field",
                worst_low_k_fractional_error=.06 if positive else None,
                worst_normalized_low_k_fractional_error=.02 if positive else None,
                false_saturation=False, missed_saturation=False, relative_ledger=1.e-16,
                ledger_passed=True, passed=not positive)


def write_json(path, obj):
    path.write_text(json.dumps(obj))


def seal(folder):
    write_json(folder/"outputs.json", {"outputs": {
        f: compare.digest(folder/f) for f in compare.ARTIFACTS}})


class SamplingComparison(unittest.TestCase):
    def setUp(self):
        work = TemporaryDirectory()
        self.addCleanup(work.cleanup)
        self.root = Path(work.name)
        for size in compare.SIZES:
            folder = self.root / "fits" / f"n{size}"
            folder.mkdir(parents=True)
            (folder/"model.json").write_text(str(size))
            config = dict(train_seeds=list(compare.training_seeds(size)), development_seed=compare.DEV_SEED,
                          in_sample_seeds=list(compare.BASE_SEEDS), in_sample_redshifts=list(compare.IN_SAMPLE_Z),
                          train_redshifts=sorted(compare.TRAIN_Z, reverse=True),
                          evaluation_redshifts=sorted(compare.DEV_Z, reverse=True),
                          records={str(s): str(s) for s in (*compare.training_seeds(size), compare.DEV_SEED)},
                          parent_protocol_sha256="physics", physics_identity={"kind": "common"},
                          training_code_sha256={"file":"digest"}, source_code_sha256="code", fit_options={},
                          baseline_model_sha256=compare.digest(self.root/"fits"/"n3"/"model.json"))
            write_json(folder/"inputs.json", config)
            write_json(folder/"summary.json", dict(complete=True, model="native_neural",
                       evaluation_roles={str(compare.DEV_SEED):"development"},
                       low_k_power_tolerance=.05, neutral_cell_threshold=.9))
            development = [row(compare.DEV_SEED, z, "development", size) for z in compare.DEV_Z]
            training = [row(s, z, "in_sample", size) for s in compare.BASE_SEEDS for z in compare.IN_SAMPLE_Z]
            compare.write_csv(folder/"rows.csv", development)
            compare.write_csv(folder/"training_late.csv", training)
            (folder/"shells.csv").write_text("sealed shell data\n")
            seal(folder)

    def test_matching_histories_and_missing_power(self):
        summary = compare.compare(self.root)
        self.assertEqual(summary, compare.compare(self.root))
        self.assertEqual(len(compare.DEV_Z), 48)
        self.assertEqual(set(compare.IN_SAMPLE_Z), {6.5,6.4,6.25,6.1})
        self.assertEqual([r["train_seeds"] for r in summary["development_at_z6_25"]], [3,6,12])
        late = next(r for r in summary["metrics"] if r["train_seeds"]==3 and r["split"]=="development_late")
        self.assertEqual(late["epochs"], 14)
        self.assertEqual(late["recall_pass_95"], 14)
        self.assertEqual(late["precision_recall_pass_95"], 0)
        with (self.root/"reports"/"late_epochs.csv").open() as stream:
            rows = list(csv.DictReader(stream))
        zeros = [r for r in rows if float(r["teacher_mass"]) == 0]
        self.assertTrue(zeros)
        self.assertTrue(all(r["nonempty_core_pass_95"] == r["nonzero_shells_pass_5pct"] == "" for r in zeros))

    def test_reject_modified_or_unpaired_data(self):
        folder = self.root/"fits"/"n6"
        with (folder/"rows.csv").open(newline="") as source:
            rows = list(csv.DictReader(source))
        rows[0]["teacher_components"] = "9"
        compare.write_csv(folder/"rows.csv", rows)
        with self.assertRaisesRegex(ValueError, "receipt"):
            compare.compare(self.root)
        seal(folder)
        with self.assertRaisesRegex(ValueError, "Teacher, native inputs"):
            compare.compare(self.root)
        rows[0] = rows[1]
        compare.write_csv(folder/"rows.csv", rows)
        seal(folder)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            compare.compare(self.root)
        self.assertFalse((self.root/"reports").exists())

    def test_changed_code_or_nested_training_data(self):
        folder = self.root/"fits"/"n12"
        config = compare.read_json(folder/"inputs.json")
        for change in (dict(training_code_sha256={"file":"other"}),
                       dict(records={**config["records"], "77014": "changed"})):
            write_json(folder/"inputs.json", dict(config, **change))
            seal(folder)
            with self.assertRaisesRegex(ValueError, "training recipe changed"):
                compare.compare(self.root)

    def test_undefined_positive_shells_are_not_passes(self):
        with (self.root/"fits"/"n6"/"rows.csv").open() as stream:
            positive = next(r for r in csv.DictReader(stream) if float(r["teacher_mass"])>0)
        positive.update(low_k_defined="7", worst_low_k_fractional_error="0")
        metrics = compare.summarize(6, "development_late", [compare.epoch(positive)])
        self.assertEqual(metrics["nonzero_teacher_epochs"], 1)
        self.assertEqual(metrics["incomplete_power_epochs"], 1)
        self.assertEqual(metrics["both_power_pass_5pct"], 0)


if __name__ == "__main__":
    unittest.main()
