"""Verify new sampling histories use training epochs, pinned physics and usable caches."""
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from . import gadi, sampling_prepare, serve, teacher_audit


class SamplingPreparation(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TemporaryDirectory()))
        self.source, self.new, self.parent = (root / name for name in ("old", "new", "parent"))
        self.seed = 77014
        self.epochs = [7., 6.25]
        self.enterContext(patch.dict(os.environ, PC_LATE_PARENT=str(self.parent), PC_NEURAL_EXPOSURE_CACHE=""))
        self.enterContext(patch.object(gadi, "TRAIN_EPOCHS", self.epochs))
        self.enterContext(patch.object(gadi, "DIM", 2))
        self.metadata = dict(identity=dict(extension_sha256="binary",
                                           inputs=dict(random_seed=self.seed, simulation_options=dict(
                                               HII_DIM=2, DIM=384, BOX_LEN=256.))), initial_conditions_sha256="new-IC")
        identity = serve.physics_identity(self.metadata)
        parent_protocol = self.parent / "evaluation/protocol.json"
        gadi.archive.freeze(parent_protocol, {"fixture": True})
        anchor = self.source / "inputs/seed77011/records.json"
        gadi.archive.freeze(anchor, [dict(seed=77011, redshift=z, physics_identity=identity) for z in self.epochs])
        self.inputs = self.source / "reports/inputs.json"
        gadi.archive.freeze(self.inputs, dict(parent_protocol_sha256=gadi.archive.digest(parent_protocol),
                                              train_redshifts=self.epochs, teacher_transport=gadi.TEACHER_TRANSPORT,
                                              records={"77011": gadi.archive.digest(anchor)}))
        (self.source / "jobs").mkdir()
        (self.source / "jobs/evaluate_0.sha256").write_text(
            f"{gadi.archive.digest(self.inputs)}  reports/inputs.json\n")
        config = dict(dimension=2, highres_dimension=384, box_len=256., seeds=[self.seed],
                      redshifts=self.epochs, analytic=gadi.TEACHER_TRANSPORT)
        self.configure = Mock(return_value=(config, {}))
        self.enterContext(patch.dict(sys.modules, highres_teacher=SimpleNamespace(teacher_config=self.configure)))
        self.simulate = self.enterContext(patch.object(teacher_audit, "generate", side_effect=self._simulate))

    def _simulate(self, parent, output, *, seeds, redshifts, dimension, highres_dimension, threads):
        self.assertEqual((seeds, redshifts, dimension, highres_dimension, threads),
                         ([self.seed], self.epochs, 2, 384, 32))
        rows = []
        fields = dict(source=np.ones((2,)*3), capacity=np.ones((2,)*3), native_es_xHI=np.full((2,)*3, .4))
        for z in redshifts:
            folder = output / f"z{z:g}"
            native, truth = folder / "source.npz", folder / "fields.npz"
            if not native.is_file():
                folder.mkdir(parents=True)
                gadi.archive.freeze(folder / "native.json", {**self.metadata, "identity":{
                    **self.metadata["identity"], "redshift": z}})
                np.savez(native, **fields)
                np.savez(truth, teacher_xHI=np.full((2,)*3, .3), **fields)
            rows.append(dict(seed=self.seed, redshift=z, dimension=2, highres_dimension=384, box_len=256.,
                             native_directory=folder, teacher_fields=truth, initial_conditions_sha256="new-IC",
                             native_sha256={"source.npz": gadi.archive.digest(native)}, teacher_sha256=gadi.archive.digest(truth)))
        return list(reversed(rows))

    def test_new_seed_trains_on_original_grid_and_validates_reused_cache(self):
        sampling_prepare.prepare(self.new, self.source, self.seed)
        folder = self.new / "inputs/seed77014"
        rows = gadi.archive.read(folder / "records.json")
        self.assertEqual([row["redshift"] for row in rows], self.epochs)
        for row in rows:
            self.assertEqual(row["teacher_transport"]["provenance"]["kind"], "audited_generation")
            cache = Path(row["training_cache"])
            np.testing.assert_array_equal(np.load(cache / "truth.npy"), np.full((2,)*3, .3))
            self.assertEqual(gadi.archive.digest(cache / "receipt.json"), row["training_cache_receipt"])
        published = (folder / "records.json").read_bytes()
        sampling_prepare.prepare(self.new, self.source, self.seed)
        self.assertEqual((folder / "records.json").read_bytes(), published)
        (Path(rows[0]["training_cache"]) / "capacity.npy").write_bytes(b"bad")
        with self.assertRaisesRegex(ValueError, "Changed training cache array"):
            sampling_prepare.prepare(self.new, self.source, self.seed)

    def test_design_drift_or_evaluation_seed_rejected_before_generation(self):
        for seed in (77021, 88231, 88241):
            with self.assertRaisesRegex(ValueError, "outside the added training set"):
                sampling_prepare.prepare(self.new, self.source, seed)
        self.configure.return_value[0]["highres_dimension"] = 192
        with self.assertRaisesRegex(ValueError, "geometry"):
            sampling_prepare.prepare(self.new, self.source, self.seed)
        with self.inputs.open("a") as output:
            output.write(" ")
        with self.assertRaisesRegex(ValueError, "differs from its evaluation receipt"):
            sampling_prepare.prepare(self.new, self.source, self.seed)
        self.simulate.assert_not_called()

    def test_changed_native_identity_never_publishes_training_manifest(self):
        self.metadata["identity"]["extension_sha256"] = "different binary"
        with self.assertRaisesRegex(ValueError, "native physics differs"):
            sampling_prepare.prepare(self.new, self.source, self.seed)
        self.assertFalse((self.new / "inputs/seed77014/records.json").exists())


if __name__ == "__main__":
    unittest.main()
