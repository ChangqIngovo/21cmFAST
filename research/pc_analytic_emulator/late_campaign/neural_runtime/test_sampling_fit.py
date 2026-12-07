import csv
import io
import os
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from . import sampling_fit as fit


class SamplingFitTests(TestCase):
    def test_nested_fits_freeze_original_and_separate_splits(self):
        temp = self.enterContext(TemporaryDirectory())
        directory = Path(temp)
        baseline = directory / "baseline"
        root = directory / "sampling"
        parent = directory / "physics"
        protocol = parent / "evaluation/protocol.json"
        fit.archive.freeze(protocol, {"analytic": "fixture"})
        (directory / "sources.sha256").write_text("fixture")
        self.enterContext(patch.object(fit, "CODE_ROOT", directory))
        self.enterContext(patch.dict(os.environ, PC_LATE_PARENT=str(parent)))
        for owner, attr in ((fit.gadi, "TRAIN_EPOCHS"), (fit.gadi, "EVAL_EPOCHS")):
            self.enterContext(patch.object(owner, attr, [6.25]))
        self.enterContext(patch.object(fit, "IN_SAMPLE_Z", (6.25,)))

        capacity = np.random.default_rng(13).uniform(.5, 1.5, (32,)*3)
        neutral = np.ones_like(capacity)
        arrays = (neutral, np.zeros_like(capacity), capacity, neutral, None, None)
        physics = {"native_physics": "abc", "native_extension_sha256": "def"}
        self.enterContext(patch.object(fit.gadi, "read_arrays", return_value=arrays))
        self.enterContext(patch.object(fit.gadi, "inspect", return_value=physics))
        self.enterContext(patch.object(fit.network, "predict", return_value=(neutral, 0.)))
        train_calls = []

        def train(samples, **kwargs):
            train_calls.append(len(list(samples())))
            return {"n": train_calls[-1]}

        self.enterContext(patch.object(fit.network, "fit", side_effect=train))

        def seal(directory, name, paths):
            job = directory / "jobs" / (name + ".sha256")
            job.parent.mkdir(parents=True, exist_ok=True)
            job.write_text("".join(f"{fit.archive.digest(p)}  {p.relative_to(directory)}\n" for p in paths))

        original_records = {}
        references = {}
        for seed in (*fit.training_seeds(12), fit.DEV_SEED):
            owner = baseline if seed in (*fit.BASE_SEEDS, fit.DEV_SEED) else root
            record = dict(seed=seed, redshift=6.25, initial_conditions_sha256=f"ic-{seed}",
                          sha256={"native": f"native-{seed}"}, physics_identity=physics,
                          teacher_transport=dict(**fit.gadi.TEACHER_TRANSPORT,
                                                 parent_protocol_sha256=fit.archive.digest(protocol)))
            folder = owner / "inputs" / f"seed{seed}"
            if seed != fit.DEV_SEED:
                fit.gadi.cache_training(record, folder / "training" / "z6.25")
            manifest = folder / "records.json"
            fit.archive.freeze(manifest, [record])
            seal(owner, f"prepare_{seed}", [manifest])
            if owner == baseline:
                references[str(seed)] = fit.archive.digest(manifest)
                original_records[seed] = record

        reports = baseline / "reports"
        fit.experiment.run([original_records[s] for s in fit.BASE_SEEDS], [original_records[fit.DEV_SEED]],
                           fit.load, reports, physics_identity=physics, seed_roles={fit.DEV_SEED:"development"})
        model = reports / "model.json"
        outputs = reports / "outputs.json"
        fit.archive.freeze(outputs, {"outputs":{"model.json":fit.archive.digest(model)}, "records":references})
        seal(baseline, "evaluate_0", [model, outputs])

        self.enterContext(patch("sys.stdout", new_callable=io.StringIO))
        for n in fit.SIZES:
            fit.run(root, baseline, n)
            output = root / "fits" / f"n{n}"
            if n == 3:
                self.assertEqual((output / "model.json").read_bytes(), model.read_bytes())
            with (output / "rows.csv").open() as stream:
                self.assertEqual({int(r["seed"]) for r in csv.DictReader(stream)}, {fit.DEV_SEED})
            with (output / "training_late.csv").open() as stream:
                self.assertEqual([(int(r["seed"]), r["role"]) for r in csv.DictReader(stream)],
                                 [(s, "in_sample") for s in fit.BASE_SEEDS])
            self.assertEqual(fit.archive.read(output / "outputs.json"), fit.output_receipt(output))
            fit.run(root, baseline, n)
        self.assertEqual(train_calls, [3, 6, 12])
        with (root / "fits/n6/training_late.csv").open("a") as stream:
            stream.write("changed\n")
        with self.assertRaisesRegex(ValueError, "Published fit"):
            fit.run(root, baseline, 6)

        # A newly sealed development manifest cannot replace the one actually used by n=3.
        path = baseline / f"inputs/seed{fit.DEV_SEED}/records.json"
        path.write_text(path.read_text() + "\n")
        seal(baseline, f"prepare_{fit.DEV_SEED}", [path])
        with self.assertRaisesRegex(ValueError, "Original training or development"):
            fit.run(root, baseline, 12)
