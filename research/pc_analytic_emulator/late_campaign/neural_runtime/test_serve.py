"""Exercise the native NPZ command with a fitted model and no target at inference."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from research.pc_analytic_emulator.late_candidate import local_bound, sha
from . import experiment, network, serve


class NativeCliTest(unittest.TestCase):
    def test_fitted_model_cli_and_receipts(self):
        def sample(seed):
            rng = np.random.default_rng(seed)
            cap = rng.uniform(.8, 1.2, size=(8,)*3)
            source = 1.9*cap*(rng.random(cap.shape) > .35)
            upper = local_bound(source, cap, 7., 256.)
            native = np.clip(1. - .7*source/cap, 0., 1.)
            truth = upper * .35
            return native, source, cap, truth, None, None

        fields = {s:sample(s) for s in (901, 902)}
        x, s, c = fields[902][:3]
        arrays = dict(native_es_xhi=x, source=s, capacity=c)
        opts = dict(random_seed=902, simulation_options=dict(HII_DIM=8, DIM=24, BOX_LEN=256., N_THREADS=1))
        meta = dict(identity=dict(inputs=opts, extension_sha256="test-native", redshift=7.),
                    initial_conditions_sha256="ic902",
                    array_sha256={k:hashlib.sha256(np.ascontiguousarray(a)).hexdigest() for k,a in arrays.items()})
        rows = [dict(seed=seed, redshift=7., initial_conditions_sha256=f"ic{seed}") for seed in (901, 902)]
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            experiment.run(rows[:1], rows[1:], lambda row: fields[row["seed"]], root/"training",
                           seed_roles={902:"development"}, train_options={"epochs":1},
                           physics_identity=serve.physics_identity(meta))
            model_path = root/"training"/"model.json"
            model = json.loads(model_path.read_text())
            native, meta_path, out = root/"source.npz", root/"native.json", root/"prediction.npz"
            np.savez(native, **arrays)
            meta_path.write_text(json.dumps(meta))
            env = dict(os.environ, PYTHONPATH=os.pathsep.join(str(Path(p).resolve()) for p in sys.path),
                       OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
            cmd = [sys.executable, "-m", serve.__name__, "--model", str(model_path),
                   "--native", str(native), "--output", str(out)]
            run = subprocess.run(cmd, env=env, capture_output=True, text=True, check=False)
            self.assertEqual(run.returncode, 0, run.stderr)
            with np.load(out, allow_pickle=False) as pred:
                y, ion = pred["xHI"], pred["xHII"]
                np.testing.assert_array_equal(pred["delta_xHI"], y-x)
                np.testing.assert_array_equal(ion, 1.-y)
                self.assertTrue(np.all((y >= 0.) & (y <= local_bound(s, c, 7., 256.))))
                absorbed = np.sum(np.multiply(c, ion, dtype=np.longdouble))
                emitted = np.sum(s, dtype=np.longdouble)
                residual = abs(emitted - absorbed - float(pred["predicted_unabsorbed_photons"]))/emitted
                self.assertLessEqual(residual, 1.e-10)
                self.assertAlmostEqual(residual, float(pred["relative_photon_residual"]), places=16)
                self.assertEqual(int(pred["seed"]), 902)
                self.assertEqual(float(pred["redshift"]), 7.)
                self.assertEqual(str(pred["native_sha256"]), sha(native))
                self.assertEqual(str(pred["model_sha256"]), sha(model_path))
            with self.assertRaises(FileExistsError):
                serve.serve(model_path, native, out)
            out.unlink()
            def rounded(m, x, s, c, z, u, **kwargs):
                y = u.copy()
                reserve = np.sum(s,dtype=np.longdouble)-np.sum(np.multiply(c,1.-y,dtype=np.longdouble))
                y.flat[0] = np.nextafter(u.flat[0], np.inf)
                return y, float(reserve)
            with patch.object(network, "predict", side_effect=rounded):
                serve.serve(model_path, native, out)
            with np.load(out, allow_pickle=False) as pred:
                np.testing.assert_array_equal(pred["xHI"], local_bound(s,c,7.,256.))
            out.unlink()
            meta["array_sha256"]["capacity"] = "incorrect-digest"
            meta_path.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "Native array"):
                serve.serve(model_path, native, out)
            meta["identity"]["extension_sha256"] = "another-extension"
            meta_path.write_text(json.dumps(meta))
            with self.assertRaisesRegex(ValueError, "physics"):
                serve.serve(model_path, native, out)
            digest = model["training_provenance"]["training_code_sha256"]["field.py"]
            model["training_provenance"]["training_code_sha256"]["field.py"] = "changed-code"
            model_path.write_text(json.dumps(model))
            with self.assertRaisesRegex(ValueError, "implementation"):
                serve.serve(model_path, native, out)
            model["training_provenance"]["training_code_sha256"]["field.py"] = digest
            model["weights_sha256"] = "incorrect-weights"
            model_path.write_text(json.dumps(model))
            with self.assertRaisesRegex(ValueError, "weights"):
                serve.serve(model_path, native, out)
            self.assertFalse(out.exists())
