import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from . import history_training as history


class TrainingHistoryTest(unittest.TestCase):
    seed = 77011

    def row(self, z, ic, directory):
        return dict(seed=self.seed, redshift=z, split="train", initial_conditions_sha256=ic,
                    sha256={"native":"a", "emulator":"b", "pc_teacher":"c"},
                    **{key:str(directory / key) for key in history.experiment.prior.FIELD_KEYS})

    def test_verified_merge_requires_full_grid_and_common_ic(self):
        config = history.experiment
        with tempfile.TemporaryDirectory() as scratch:
            out = Path(scratch)
            original = [self.row(z, "ic1", out) for z in config.TRAIN_EPOCHS]
            new = [self.row(z, "ic1", out) for z in history._missing(original)]
            self.assertEqual((len(original), len(new)), (10, 36))
            with patch.object(config.archive, "indexed_records", return_value=new):
                rows, receipt = history._assemble(out, self.seed, original)
                self.assertEqual([r["redshift"] for r in rows], config.BLIND_EPOCHS)
                self.assertEqual((receipt["generated"], receipt["reused"]), (36, 10))
                new[0]["initial_conditions_sha256"] = "other"
                with self.assertRaises(ValueError):
                    history._assemble(out, self.seed, original)
                new[0]["initial_conditions_sha256"] = "ic1"
                new.pop()
                with self.assertRaises(ValueError):
                    history._assemble(out, self.seed, original)

    def test_evaluation_seed_cannot_be_generated(self):
        with self.assertRaisesRegex(ValueError, "outside the training split"):
            history._directory(Path("work"), Path("archive"), 88231)
