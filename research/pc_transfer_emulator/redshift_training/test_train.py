import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from research.pc_transfer_emulator.redshift_training import train


class RedshiftFitTests(unittest.TestCase):
    def test_empty_and_undersupplied_snapshots_redistribute_quota(self):
        self.assertEqual(train.quotas({20: 0, 8: 1, 7: 10, 6: 10}, 8),
                         {20: 0, 8: 1, 7: 4, 6: 3})
        with self.assertRaisesRegex(ValueError, "available 2"):
            train.quotas({8: 2, 7: 0}, 3)

    def test_input_coverage_reproducibility_and_frozen_fit(self):
        seed = 42
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            samples = root / "samples"
            folder = samples / f"seed{seed}"
            folder.mkdir(parents=True)
            for z in train.redshifts():
                t = (np.linspace(0, 1, 400) if 6 <= z <= 9 else np.array([]))
                np.savez(folder / f"z{z:g}.npz", seed=seed, z=z, t=t,
                         correction=0.5 - 0.1 * t + np.square(t) / 20)
            output = root / "fits"
            report = train.train(samples, output, seed=seed, budget=800)
            self.assertEqual(report, train.train(samples, output, seed=seed, budget=800))
            second = train.train(samples, root / "repeat", seed=seed, budget=800)
            self.assertEqual(report, second)
            for arm, details in report["arms"].items():
                rows = details["snapshots"]
                self.assertEqual(sum(r["selected"] for r in rows), 800)
                self.assertTrue(all(r["selected"] <= r["available"] for r in rows))
                fitted = json.loads((output / arm / "model.json").read_text())
                self.assertEqual(fitted["train_seed"], seed)
                expected = set(train.LATE) if arm == "late" else {
                    z for z in train.redshifts() if 6 <= z <= 9}
                self.assertEqual(set(fitted["train_epochs"]), expected)
            (output / "late" / "model.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "checksum"):
                train.train(samples, output, seed=seed, budget=800)


if __name__ == "__main__":
    unittest.main()
