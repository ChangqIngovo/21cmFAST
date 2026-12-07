import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from research.pc_analytic_emulator import late_candidate as ref
from research.pc_analytic_emulator.late_campaign.island_runtime import correction_predict, residual_model


class TestCorrectionServing(unittest.TestCase):
    def test_serve_without_teacher_and_reject_unmatched_physics(self):
        cap = np.ones((8,) * 3)
        source = np.full_like(cap, .25)
        native = np.full_like(cap, .8)
        frozen = 1. - source
        fields = dict(source=source, capacity=cap, native_es_xHI=native)
        base = dict(xHI=frozen, predicted_unabsorbed_photons=0.)
        # Simulate only the verified snapshot reader. No labels are present at inference.
        fit = residual_model.fit([(native, source, cap, frozen)], samples_per_snapshot=64)
        bundle = dict(schema="pc-native-correction-1", frozen_budget_source="frozen_v2",
                      native_physics_identity={"id": "A"}, dimension=8, box_cMpc=256.,
                      models={"signed_correction": fit})
        with tempfile.TemporaryDirectory() as d:
            folder = Path(d)
            model_file, source_file, baseline = (folder / k for k in ("model.json", "source.npz", "base.npz"))
            source_file.touch()
            baseline.touch()
            model_file.write_text(json.dumps(bundle))
            def serve(out):
                correction_predict.serve(model_file, "signed_correction", source_file, 6.25, out, baseline=baseline)
            dest = folder / "out.npz"
            with patch.object(ref, "snapshot", return_value=({"id":"A"}, fields, base, 12)):
                serve(dest)
                with np.load(dest, allow_pickle=False) as output:
                    np.testing.assert_allclose(output["xHI"], frozen, atol=1.e-12)
                    np.testing.assert_array_equal(output["delta_xHI"], output["xHI"] - native)
                    self.assertLess(output["relative_photon_residual"], 1.e-10)
                with self.assertRaises(FileExistsError):
                    serve(dest)
            with patch.object(ref, "snapshot", return_value=({"id":"B"}, fields, base, 12)):
                with self.assertRaisesRegex(ValueError, "physics"):
                    serve(folder / "mismatched.npz")

    def test_inconsistent_frozen_reserve(self):
        cap = np.ones((4,) * 3)
        with self.assertRaisesRegex(ValueError, "unabsorbed"):
            correction_predict.checked_budget(.2*cap, cap, .8*cap, 5.)
